# Switchyard design

Switchyard is a C# inference engine for laptops, desktops, and local servers. Its first deployment goal is to serve a coding model larger than GPU memory on a single desktop. A developer should be able to ask Pi on a MacBook a question about a local file. Switchyard on the Windows desktop generates a tool call, Pi reads the file on the MacBook, and Switchyard uses the result to answer.

**Current state.** The [CLI](../README.md#apple-silicon-smoke-run) generates text with a small, dense Llama model on CPU. The service, Qwen support, and hybrid execution below are proposed. The [implementation plan](plan.md) gives the order of work and the evidence required at each step.

## Scope and constraints

- **Runtime ownership.** Implement GGUF loading, tokenization, model execution, CPU kernels, sampling, and placement in C#. Use vendor libraries and device kernels for GPU work. Use llama.cpp as an external reference for correctness and timing only.
- **First deployment.** Optimize for one interactive user, one loaded model, and one active generation per process. Verify CUDA on Windows and Linux from the first GPU milestone. The Apple Silicon MacBook runs the CPU tests and the local development service.
- **Portability.** Choose placement from the model, available memory, and supported operations. Keep CUDA types behind the execution boundary. ROCm, Metal, multiple GPUs, and concurrent batching are later options.
- **Compatibility.** Start with the part of OpenAI Chat Completions used by a test script and Pi. An Anthropic Messages adapter can reuse the same runtime later.

## From a request to a token

The proposed CLI and HTTP host share one generation loop. Model weights persist across requests. Each request gets its own mutable state so a cancelled turn cannot affect the next one.

| Lifetime | Owner | Responsibilities |
| --- | --- | --- |
| Model | Loader and model implementation | Validate GGUF metadata and tensor shapes, own the weight storage, tokenizer, chat format, and stop token IDs. |
| Model | Execution plan | Assign weights and operations to devices, reserve memory for the configured context, and own device buffers and transfer resources. |
| Request | Generation session | Own token position, key/value (KV) cache, scratch space, sampling state, incremental text decoder, and cancellation. |
| Invocation | CLI or HTTP adapter | Translate input, consume incremental output, and format the final stop reason and usage. |

**Load once.** Read the tensor directory before allocating weights. Validate block sizes, offsets, bounds, and required tensors with checked 64-bit arithmetic. Resolve the architecture and a feasible device plan before loading. Keep large weights packed in mapped or bounded storage. A backend can unpack tiles into reusable scratch. Use the existing expanded FP32 path as a small-model reference.

**Prefill.** For chat, render the selected model's template once. Tokenize the complete prompt and check the context budget including requested output. Process the prompt into the session's KV cache. The final prompt position produces the first logits. Start with serial evaluation for parity, then batch prompt tokens so they can reuse weights. In a mixture-of-experts (MoE) layer, group prompt tokens by selected expert and scatter weighted results back to their original positions.

**Decode.** Sample from the logits, emit each complete piece of text, and advance the cache with the new token if another step is needed. Keep incomplete UTF-8 sequences across token boundaries. A single completion and a stream consume the same events. Check cancellation during prefill and decode. Release the session after outstanding device work and writes have stopped, including on disconnect.

**Follow-up turns.** Start each request from its supplied history. Pi can resend a long shared prefix after each tool call. If processing that prefix dominates follow-up latency, test reuse of the longest identical token prefix for the same model, template, and execution settings. Invalidate the divergent cache suffix and bound retained memory.

## HTTP and Pi

The proposed host listens on loopback by default and serves a configured model ID. A remote client can reach the desktop through a private tunnel. The operator chooses the GGUF path at startup. Report readiness after validation, placement, and a successful warm-up step.

- Accept `POST /v1/chat/completions` with `model`, text `messages`, `stream`, and `max_completion_tokens` or its legacy alias `max_tokens`. Start with deterministic greedy decoding. Validate the request before sending stream headers. Return a structured `400` for unsupported options, invalid history, or context overflow, `404` for an unknown model, and `429` when the generation slot is busy.
- Return a `chat.completion` response or server-sent `chat.completion.chunk` events. Stream the assistant role and content deltas, finish with `stop` or `length`, then send `data: [DONE]`. For `stream_options.include_usage`, insert the usage chunk with empty `choices` just before the terminator. Count tokens in the engine. A failed stream must end without a success marker. [Chat Completions reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create/)
- Configure Pi with `api: "openai-completions"`, a `baseUrl` ending in `/v1`, and the served model ID and limits. Test plain streaming with `--no-tools` first. Record the Pi version and save a minimal request fixture to catch changes in the fields it sends. [Pi provider setup](https://docs.earendil.com/pi/latest/models) · [Compatibility settings](https://docs.earendil.com/pi/latest/models-configuration)
- For coding, render the client's tool definitions using the Coder template. Parse function and parameter tags across token boundaries. Validate the complete call, emit an indexed `tool_calls` delta with a stable ID, function name, and JSON-encoded arguments, then finish with `tool_calls`. On the next request, match the client's `tool_call_id` with the preceding assistant call and render the result into the prompt. [Qwen3-Coder model and tool format](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct)

## Model support

TinyStories has a 128-token context and no chat template. Its HTTP fixture passes through the text of a single user message so the CLI and HTTP output can be compared exactly. Use Qwen3 for multi-turn chat.

The current [Llama forward pass](../src/Switchyard/LlamaModel.cs) derives head width from embedding width divided by query heads. Both target Qwen models would yield 64 by that rule. Their actual head width is **128**. Read key and value lengths from GGUF metadata, size query and attention buffers independently from the residual stream, and apply per-head Q/K RMS normalization before rotary position encoding. [Qwen3 configuration](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json) · [Coder configuration](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/blob/main/config.json) · [Attention implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py)

| Target | Layers | Residual width | Query heads × width | KV heads × width | Feed-forward |
| --- | ---: | ---: | ---: | ---: | --- |
| Qwen3-0.6B | 28 | 1,024 | 16 × 128 | 8 × 128 | Dense |
| Qwen3-Coder-30B-A3B-Instruct | 48 | 2,048 | 32 × 128 | 4 × 128 | 8 of 128 experts per layer |

Both [reference GGUFs](plan.md#reference-artifacts) use the `gpt2` tokenizer family with the `qwen2` pre-tokenizer. Implement byte-level BPE using the file's merge ranks, special tokens, and BOS/EOS settings. Select a tested chat formatter for each model and compare rendered prompts with its published template. The 0.6B model shares its embedding and output matrix. Coder supplies a separate output matrix.

**Routing belongs to the model.** For Coder, the router scores 128 experts, selects the top eight, and renormalizes their probabilities. Each selected expert applies gate, up, and down projections. Combine the weighted outputs once before the residual addition. Placement determines where those exact experts run. A cache miss must preserve the selected experts and their weights. [Qwen3 MoE implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py)

## Memory planning

Compute the expert budget from usable device memory after accounting for non-expert weights placed there, KV at the requested context, temporary buffers, and headroom. Check available host memory for the CPU weights and staging buffers. On shared-memory systems, account for all allocations against the physical pool once. Use measured CPU throughput and transfer costs to choose among feasible placements. [MoE inference survey](moe-survey.md#first-measurements)

### Worked example

The development desktop has a Ryzen CPU, 128 GB of RAM, and a 10 GB RTX 3080. These capacities are inputs to this example only.

The target model contains about **16.75 GiB** of packed weights. Expanding 30.53 billion parameters to FP32 would use about **113.7 GiB** before runtime allocations. The file's `Q4_K_M` label describes a mix of encodings. Dispatch by the type of each tensor. [Reference Coder GGUF](https://huggingface.co/ggml-org/Qwen3-Coder-30B-A3B-Instruct-GGUF/blob/main/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf)

| Allocation | Estimate from this artifact |
| --- | ---: |
| 144 expert tensors in `Q4_K` | 15.19 GiB |
| All other tensors in `Q8_0` and `F32` | 1.56 GiB |
| FP16 KV per token, one sequence, 48 layers × 2 × 4 heads × 128 elements × 2 bytes | 96 KiB |
| FP16 KV at 8,192 / 32,768 total positions | 0.75 / 3 GiB |

For example, if **8 GiB** is available for weights and KV after reserving workspace and headroom, placing all non-expert tensors and an 8,192-position FP16 cache on the GPU leaves **5.69 GiB** for experts. At 32,768 positions that drops to **3.44 GiB**. These are planning estimates. Use actual free memory, cache precision, allocation overhead, and measured peaks to size each run. Report the effective context limit and placement. If a plan exceeds the budget, move work to CPU or fail with the required and available bytes.

## Which work to move

One expert's three packed matrices occupy 2.53 MiB (`3 × 2,048 × 768 × 144 bytes / 256 weights`). A single decode step selects 384 layer-specific experts, about **972 MiB** of logical weight reads. Uploading every selected expert on demand could therefore move nearly 1 GiB over PCIe per token. A 2,048-element FP32 hidden vector is only 8 KiB, but exchanging it at every layer can introduce 48 synchronization points. [Q4_K block layout](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h)

Compare three placements under the same VRAM cap.

1. **Contiguous layers.** Split the stack once. Keep each layer's attention, KV, and experts together. This provides a baseline with few device crossings.
2. **GPU attention and fixed experts.** Reserve GPU space for attention and KV. Fill the remaining budget with frequently selected experts from a calibration trace. Run other experts from host RAM on the CPU. For a mixed layer, send one activation and routing data to the CPU, compute both groups concurrently where possible, and return one weighted partial sum. Measure wait time at the join.
3. **Adaptive residency.** Use routing traces to estimate reuse and copy costs before building an eviction policy. Compare with fixed placement on held-out prompts. Retain it only if reduced CPU work pays for transfers and synchronization in end-to-end tests.

Prefill can touch most experts in a layer across a batch. Tune it separately from one-token decode. The [benchmark protocol](plan.md#benchmark-protocol) defines the comparison.
