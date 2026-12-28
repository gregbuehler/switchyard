# Switchyard documentation

Start with the [quickstart](../README.md#quickstart) or the [download and installation examples](guides/examples.md).

## Run and serve

| Goal | Guide |
| --- | --- |
| Select a model, run chat, set effort or watch a remote service | [Command line](guides/cli.md) |
| Connect an application, stream text or handle tool calls | [HTTP API](guides/http-api.md) |
| Return JSON or handle a coding agent’s tools | [Structured output](guides/structured-output.md) and [Qwen3-Coder tools](guides/coder-tools.md) |
| Find and reuse measured settings | [Local tuning](guides/tuning.md) |
| Reduce KV and attention memory | [Long context](guides/long-context.md) |
| Reuse history within a memory budget | [Prompt caching](guides/prompt-cache.md) |
| Run a model larger than VRAM | [CUDA execution](guides/cuda.md) and [expert placement](guides/placement.md) |
| Compare per-layer expert encodings | [Mixed precision](guides/mixed-precision.md) |

## Develop and evaluate

- [Runtime architecture](architecture/runtime.md) follows the path from GGUF metadata to a generated token.
- [Add a model family](architecture/adding-models.md) identifies the extension points, restrictions and acceptance tests.
- [Granite 3.1](architecture/granite.md) provides a small routed example and a llama.cpp reference comparison.
- [Sparse execution](architecture/moe.md) and [packed quantization](architecture/k-quants.md) describe the expert scheduler and CPU kernels.
- [Benchmarks](benchmarks/README.md) includes current checks, reference model digests and the historical performance archive.
- [Contributing](../CONTRIBUTING.md) covers building, testing and review.

## Future work

The [roadmap](roadmap.md) tracks open questions. The [engine survey](research/moe-survey.md) and [inference experiments](research/inference-options.md) include proposed techniques. The CLI guide lists the commands that work today.
