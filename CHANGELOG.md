# Changelog

## 0.2.0

- Open the URL printed by `switchyard serve` to [chat in your browser](README.md#connect-an-app). The interface ships inside the executable and works offline.
- Stream plain-text replies, stop generation, see output token counts and adjust temperature or the output limit. Conversation history lives in the current tab. Raw completion models receive only the latest prompt.

## 0.1.0

First developer preview of Switchyard, a local C# inference engine for GGUF models.

- [Search Hugging Face and pull GGUFs](docs/guides/cli.md#download-from-hugging-face) into `./models`. Select a file or quantization, pin a revision and verify downloads with SHA-256.
- Run a model in the terminal or serve it through [OpenAI Chat Completions](docs/guides/http-api.md). Stream replies, reuse prompt prefixes and monitor a local or remote service with `switchyard top`.
- [Inspect a GGUF](docs/guides/cli.md) before loading it. The [compatibility table](README.md#compatibility) covers dense Qwen3, Qwen3 MoE, hybrid Qwen, Granite MoE and raw Llama completion.
- Use [JSON Schema constraints](docs/guides/structured-output.md) for direct answers or call functions with supported Qwen templates. The client executes tools.
- Split supported models between system RAM and a single NVIDIA GPU. [CUDA](docs/guides/cuda.md) is experimental. Rolling expert placement and streamed prefill are opt-in.
- Compare prompt time, generation speed and [answer quality](docs/benchmarks/README.md) on the same requests.

### Limits

The service handles one model and one active generation at a time. It listens on loopback without authentication. GPU memory settings can have a large effect on long prompts. Hybrid MoE models run on CPU and cannot reuse prompt prefixes. The optional Metal output experiment requires a separate source build.

[Installation and checksums](docs/guides/installation.md) · [First chat](README.md#quickstart) · [Known areas for improvement](docs/roadmap.md)
