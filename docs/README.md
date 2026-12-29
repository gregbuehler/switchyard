# Switchyard documentation

New to Switchyard? [Install the CLI](guides/installation.md), [chat with a small model](../README.md#quickstart), then [connect a client](../README.md#connect-an-app). See the [changelog](../CHANGELOG.md) for the scope and limitations of the developer preview.

## Run and serve

| Goal | Guide |
| --- | --- |
| Check a small model or build the Metal experiment | [Reference models and examples](guides/examples.md) |
| Search Hugging Face and download a GGUF | [Model downloads](guides/cli.md#download-from-hugging-face) |
| Select a model, run chat, set effort or watch a remote service | [Command line](guides/cli.md) |
| Connect an application, stream text or handle tool calls | [HTTP API](guides/http-api.md) |
| Return JSON or handle a coding agent’s tools | [Structured output](guides/structured-output.md) and [Qwen3-Coder tools](guides/coder-tools.md) |
| Find and reuse measured settings | [Local tuning](guides/tuning.md) |
| Reduce KV and attention memory | [Long context](guides/long-context.md) |
| Reuse history within a memory budget | [Prompt caching](guides/prompt-cache.md) |
| Run a model larger than VRAM | [CUDA execution](guides/cuda.md) and [expert placement](guides/placement.md) |
| Compare per-layer expert encodings | [Mixed precision](guides/mixed-precision.md) |

## How inference works

Follow the diagrams for [one generation session](architecture/runtime.md#from-a-request-to-a-token), [a prompt cache hit](guides/prompt-cache.md#storage-and-correctness), [CPU and GPU expert placement](../README.md#how-a-model-larger-than-vram-runs), [large CUDA batches](guides/cuda.md#large-moe-prompts) or [a tool call and its result](guides/http-api.md#function-calling).

## Develop and evaluate

- [Runtime architecture](architecture/runtime.md) follows the path from GGUF metadata to a generated token.
- [Add a model family](architecture/adding-models.md) identifies the extension points, restrictions and acceptance tests.
- [Granite 3.1](architecture/granite.md) provides a small routed example and a llama.cpp reference comparison.
- [Qwen3.6 hybrid MoE](architecture/qwen35.md) describes the text decoder, recurrent state and native prediction experiment.
- [Sparse execution](architecture/moe.md) and [packed quantization](architecture/k-quants.md) describe the expert scheduler and CPU kernels.
- [Benchmarks](benchmarks/README.md) includes current checks, reference model digests and the historical performance archive.
- [Contributing](../CONTRIBUTING.md) covers building, testing and review. The [release guide](releasing.md) explains how to rehearse builds and publish a version.

## Future work

The [Unsloth, NVFP4 and Strata investigation](research/unsloth-and-strata.md) lists compatible Coder exports and evaluates which performance techniques could transfer to Switchyard.

The [roadmap](roadmap.md) tracks open questions. The [engine survey](research/moe-survey.md) and [inference experiments](research/inference-options.md) include proposed techniques. The CLI guide lists the commands that work today.
