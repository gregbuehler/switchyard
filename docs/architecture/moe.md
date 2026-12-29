# Qwen3MoE execution

See [how the CPU and GPU split a layer](../../README.md#how-a-model-larger-than-vram-runs) during generation and [how streamed prefill handles long prompts](../guides/cuda.md#large-moe-prompts). For a smaller routed model with different attention and scaling, see [Granite 3.1](granite.md).

The CPU path accepts `qwen3moe` GGUFs with a single uniform expert width, separate gate/up/down expert tensors, normalized top-k routing and no shared experts. The [pinned Coder model](../benchmarks/methodology.md#reference-artifacts) uses 48 layers and selects 8 of 128 experts per token per layer. Each expert projects the 2,048-channel residual stream into 768 hidden channels. [Model configuration](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/blob/main/config.json) · [GGUF tensor layout](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen3moe.cpp)

## Model and placement

```sh
model=models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf
switchyard plan "$model"
switchyard run "$model" "Write a C# iterator for even numbers." --chat --stats
```

Planning validates the selected tensor shapes and storage sizes before allocating weight buffers. The pinned file contains 17,982,447,616 bytes of packed weights, including 16,307,453,952 bytes in routed experts. The loader keeps one matrix per expert and projection, backed by the original GGUF encoding in packed mode. All selected layers' weights must fit in host memory, plus runtime workspace and KV. The native Coder [direct-answer template](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/blob/main/tokenizer_config.json) ends in the assistant role marker. It rejects requests to enable thinking. The [Coder adapter](../guides/coder-tools.md) translates native XML function calls and results for Chat Completions.

[Expert routing](../../src/Switchyard/Runtime/ExpertRouting.cs) computes router scores in FP32, preferring lower expert IDs for exact ties. A stable softmax over the selected scores gives their renormalized weights. The session groups positions by expert, performs paired gate and up projections, applies SiLU to the gate and multiplies by up, then projects back to the residual width. The weighted reduction uses the original rank order for each position regardless of batch size or placement. With [mixed CUDA batches](../guides/cuda.md#combining-cpu-and-gpu-experts), the GPU can sum the first few ranks and the CPU continues from that partial sum. The optional internal `OnRoute` observer sees each evaluated layer ID, position and ranked set of IDs and weights. A cached prefix skips those positions. Speculative evaluation may visit a position more than once.

The [first full-model Windows run](../benchmarks/cuda-windows.md#full-model-on-windows) compares CPU, mixed CPU/GPU placement and llama.cpp CPU on the same short raw prompt. It also checks multi-turn chat and prefix reuse on the hybrid service. See [the new benchmarks](../benchmarks/archive/moe-performance.md) for the grouped CPU and CUDA schedulers.

## CPU expert scheduling

The [CPU scheduler](../../src/Switchyard/Cpu/CpuExperts.cs) builds one work queue per layer using only the experts assigned to the host. Each tile contains positions routed to one expert. The AVX2 scheduler with Q8 activations keeps up to 16 positions together so two eight-position products can share the same weight tile. Other paths take up to eight positions. In Q8 activation mode, all gate and up products at a position share one quantization of its normalized input. An FP32 sibling still reads the original input. Each down projection has its own activated input and quantizes it only when required.

While [CUDA attention](../guides/cuda.md#device-attention) is in flight, a single-token session can rank experts using the residual before the attention update. The CPU issues cache hints for some of the predicted host weights. These preliminary scores have their own ranking buffer. They never reach observers, placement policies or the expert scheduler. The model computes fresh scores after adding attention, then evaluates every selected expert.

During prefill, workers take the longest tiles first. A worker can evaluate a complete tile, from gate and up through down, without waiting for another expert. This takes one dispatch to the model's persistent CPU worker team. If the active set is too small to keep workers busy, they split matrix rows across the team in two dispatches, one for all gates and up projections and one for all down projections. This also covers decode with a small number of nonresident experts. Very small products run on the calling thread.

The NEON path lets faster cores claim additional row ranges. During single-token decode, AVX2 with Q8 activations also uses a shared queue when the matrices are large enough. Workers aim for about 32 jobs each across all active CPU experts. The scheduler limits the number of stripes per matrix to one per 12,288 weights and keeps the original equal split if the limit would give at most one stripe per worker. Each row stays with a single worker and retains its summation order. See the [scheduling measurements](../benchmarks/coder-longform.md#paired-prefill-and-cpu-scheduling).

The session reuses scratch buffers across layers and checks cancellation between tiles or row ranges. Each active CPU assignment needs two FP32 vectors of the expert's hidden width, plus any quantized scratch and SIMD packs. The buffers are allocated on demand and bounded by the configured batch size times the number of selected experts. For a batch of 32 positions, eight selected experts and 768 hidden channels, the two FP32 vectors total at most 1.5 MiB.

## Numerical checks

The [offline fixture](../../tests/Switchyard.Tests/MoeFixture.cs) is a one-layer GGUF with three experts, two selected per position by default and a closed-form result. [Tests](../../tests/Switchyard.Tests/MoeTests.cs) cover tie-breaking, normalization, invalid layouts, direct chat, mixed routes, packed and expanded weights, Q8 activations, batch tails and serial parity. [Scheduling tests](../../tests/Switchyard.Tests/ExpertScheduleTests.cs) compare multiworker prefill and decode to single-position execution with one through three selected experts, mixed FP32 and Q8 projections, changing tile sizes and cancellation.

The [Coder regression](../../tests/Switchyard.Tests/CoderTests.cs) uses the pinned file in `models/` or the path set by `SWITCHYARD_CODER_GGUF`. The test verifies the full layout, then loads only layer 0, the embedding, the final RMS norm and vocabulary projection. Its reference uses token 32 for `A` and tokens 32 and 0 for `A!`. The second position exercises causal attention and RoPE.

```sh
dotnet test -c Release --filter 'FullyQualifiedName~MoeTests|FullyQualifiedName~ExpertScheduleTests|FullyQualifiedName~CoderTests'
```

An independent NumPy FP32 calculation used HTTP ranges from the pinned artifact for its header, embedding and output rows 0–63, final norm, layer 0 attention and router tensors, and the 14 distinct active experts. It unpacked Q8_0 and Q4_K blocks to FP32, applied per-head Q/K normalization and split-half rotation, evaluated attention, routed each token and applied the vocabulary projection after the first layer. On the M1 Pro both top-eight lists matched exactly. Maximum absolute errors were 3.88 × 10⁻⁷ in routing weights and 9.42 × 10⁻⁶ across the 64 compared logits. Serial and grouped execution agreed exactly. The regression stores the two route lists, all 16 weights and the first five logits per prefix. This check covers one block only.
