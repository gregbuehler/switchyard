# Switchyard design

## Goal

Switchyard is a headless local inference service with a C# runtime. It should make larger models practical on laptops, desktops, and local servers by using system RAM and GPU memory together. Fast model loading, responsive prompt processing, and sustained token generation are all project goals.

Switchyard owns GGUF loading, tokenization, model execution, KV cache management, and expert placement. The host runtime and CPU path are in C#. Device backends can call vendor runtimes and libraries and use device-specific kernels. CUDA is the first GPU backend. A device interface should leave room for ROCm and other backends as hardware support expands. llama.cpp is a reference for correctness and performance and is outside Switchyard's dependency graph.

## Reference systems

| System | Role |
| --- | --- |
| Apple Silicon MacBook | CPU iteration, tiny-model correctness checks, and local HTTP testing. |
| Windows desktop with Ryzen, 128 GB RAM, and RTX 3080 with 10 GB VRAM | First CUDA deployment and the reference system for models larger than VRAM. |
| Linux with an NVIDIA GPU | Verify the same CUDA backend and service on Linux in the first CUDA milestone. |

CPU and GPU capabilities should inform placement decisions. The reference desktop gives us a concrete configuration to measure while the runtime supports different CPU and GPU combinations over time.

## Service interface

Start with OpenAI-compatible `POST /v1/chat/completions` for ordinary and streaming responses. A basic API script should be able to send a chat request, and Pi should be able to connect through its custom-provider configuration. Chat templates translate messages into the format expected by the selected model. Anthropic compatibility can follow when a client requires it. [Pi custom-provider documentation](https://docs.earendil.com/pi/latest/custom-provider)

Plain chat through Pi validates the streaming interface. A complete Pi tool-call round trip also needs a model that can produce tool calls, a parser that exposes those calls in the API response, and support for feeding tool results back into the conversation.

## Milestones

### 1. Headless service on the MacBook

Serve the existing TinyStories fixture from a headless process. Verify greedy completion through the CLI and use it for a reproducible HTTP smoke test. Add Qwen3-0.6B for realistic chat-template, multi-turn, and streaming checks. Exercise the API with a script and connect Pi as a custom provider.

### 2. Hybrid MoE inference on the desktop

Serve Qwen3-Coder-30B-A3B-Instruct on the Ryzen/3080 with weights split across system RAM and VRAM. Start with fixed expert placement so that CPU execution, GPU execution, and transfer costs can be measured separately. Evaluate GPU expert caching against that baseline. Verify the same CUDA backend on Windows and Linux and complete one Pi tool-call round trip with the coding model.

| Model | Purpose |
| --- | --- |
| TinyStories 15M Q8_0, about 27 MB | Fast GGUF, forward-pass, and HTTP smoke fixture. [Model file](https://huggingface.co/ggml-org/tiny-llamas/blob/main/stories15M-q8_0.gguf) |
| Qwen3-0.6B Q8_0, 639 MB | Small model for real chat behavior on the MacBook. [Model files](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/tree/main) |
| Qwen3-Coder-30B-A3B-Instruct Q4_K_M, about 18 GB | First useful model for Pi and the hybrid-inference benchmark. Its weights exceed the reference GPU's 10 GB VRAM. [Model files](https://huggingface.co/ggml-org/Qwen3-Coder-30B-A3B-Instruct-GGUF) |
| Qwen3-Coder-Next Q4_K_M, about 48 GB | Later stress test for a larger model that needs most of its weights in system RAM on the reference desktop. [Model files](https://huggingface.co/Qwen/Qwen3-Coder-Next-GGUF) |

## Performance evaluation

Establish a baseline on the reference desktop before choosing performance targets or trading responsiveness for model size. Compare with llama.cpp on the same hardware with the same model, quantization, prompts, and VRAM budget.

- Measure cold startup from process launch until the model can accept a request.
- Measure time to first token on a loaded model with short and long prompts.
- Measure decode throughput and per-token latency after the first token.
- Record peak system RAM and VRAM for each workload.

Separate CPU compute, GPU compute, and transfer time when evaluating placement policies. Use the results to decide whether a larger model or a more responsive configuration is preferable for interactive use.
