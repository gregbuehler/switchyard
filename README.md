# Switchyard

[![CI on main](https://github.com/gregbuehler/switchyard/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/gregbuehler/switchyard/actions/workflows/ci.yml)
[![Latest GitHub release](https://badgen.net/github/release/gregbuehler/switchyard/stable?label=latest%20release)](https://github.com/gregbuehler/switchyard/releases)
[![MIT license](https://badgen.net/badge/license/MIT/blue)](LICENSE)
[![Windows, Linux and macOS](https://badgen.net/badge/platforms/Windows%20%7C%20Linux%20%7C%20macOS/52667A)](docs/guides/installation.md#choose-a-build)

Switchyard is a C# inference engine for running GGUF language models locally. Chat in a browser or terminal or serve a model through the OpenAI Chat Completions API.

**Run models larger than VRAM** by [sharing work between the CPU and one NVIDIA GPU](#how-a-model-larger-than-vram-runs). CUDA is experimental. CPU inference works on Windows, Linux and macOS without GPU libraries or llama.cpp.

**v0.2.0 developer preview** · [Install](docs/guides/installation.md) · [Supported models](#compatibility) · [API](docs/guides/http-api.md) · [Benchmarks](#performance-vs-llamacpp) · [Changelog](CHANGELOG.md)

## Quickstart

[Install Switchyard](docs/guides/installation.md) on your `PATH` or build it locally.

<details>
<summary>Build from source</summary>

Install the [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0), then run these commands.

```sh
git clone https://github.com/gregbuehler/switchyard.git
cd switchyard
dotnet publish src/Switchyard -c Release --self-contained true -o bin
```

Use `./bin/Switchyard` in place of `switchyard` below.

</details>

Search Hugging Face, pull [Qwen3-0.6B Q8_0](docs/benchmarks/methodology.md#reference-artifacts) (610 MiB) and start a CPU chat. The revision pins the same file used in our benchmarks.

```sh
switchyard --version
switchyard search Qwen3-0.6B
switchyard pull Qwen/Qwen3-0.6B-GGUF --revision 23749fefcc72300e3a2ad315e1317431b06b590a
switchyard run Qwen3-0.6B-Q8_0 --chat
```

`pull` verifies the download and saves it in `./models`. You can now chat offline from the same directory. Try a follow-up to see prompt reuse.

```text
What does a railway switch do? Answer in one sentence.
/stats
Explain that to a five-year-old.
```

After the second reply, check the timing and cached token count. Use `/clear` to reset or `/exit` to quit.

**Trying another model?** [List files and choose a quantization](docs/guides/cli.md#download-from-hugging-face) or pass an existing GGUF path to `switchyard inspect` to check chat support and `switchyard plan` to estimate memory.

## Connect an app

Exit chat and start the server.

```sh
switchyard serve Qwen3-0.6B-Q8_0 --model-id local --monitor
```

Open [Switchyard in your browser](http://127.0.0.1:8080/) to chat with the loaded model. Press Enter to send or Shift+Enter for a new line. Use the sliders button to adjust temperature and the output token limit. Reloading the page or choosing **New chat** clears the conversation.

Use **`http://127.0.0.1:8080/v1`** and model **`local`** in an OpenAI client. The CLI takes the server root without `/v1`. Try these commands in a second terminal.

```sh
switchyard run local "What is the capital of France?" --chat --remote http://127.0.0.1:8080
switchyard top
```

The server listens on loopback without authentication and handles one generation at a time. See the [API guide](docs/guides/http-api.md) for streaming and function calls, or [configure a remote over SSH](docs/guides/cli.md#choose-where-inference-runs) to run `switchyard top --remote my-server`.

## How a model larger than VRAM runs

In [one Qwen3-Coder 30B run](docs/benchmarks/cuda-windows.md#full-model-on-windows), Switchyard held **16.75 GiB of weights in system RAM** and copied **6 GiB to the GPU**. Context and working buffers need additional memory.

Each layer of this [mixture-of-experts model](docs/architecture/moe.md) selects eight experts per token. The CPU and GPU can evaluate them in parallel.

```mermaid
flowchart LR
    accTitle: Generating one token in a Qwen3-Coder expert layer
    accDescr: The router picks eight experts. The GPU runs selected experts resident in device memory, the CPU runs the rest, and Switchyard combines the weighted results in rank order.
    route["Router picks 8 of 128"] --> gpu["GPU runs resident experts"]
    route --> cpu["CPU runs the rest"]
    gpu --> sum["Weighted sum"]
    cpu --> sum
```

Use `switchyard run model.gguf --chat --cuda --stats` for [automatic GPU budgeting](docs/guides/cuda.md). For long prompts, [streamed prefill](docs/guides/cuda.md#large-moe-prompts) can upload additional experts and reuse them across many tokens.

## Compatibility

| GGUF architecture | What you can run |
| --- | --- |
| `qwen3` | Dense models with chat, [reasoning effort](docs/guides/cli.md#effort) and tool calls on supported templates |
| `qwen3moe` | Qwen3-Coder 30B with [chat and function calls](docs/guides/coder-tools.md) |
| `qwen35moe` | [Qwen3.6 hybrid MoE](docs/architecture/qwen35.md) text generation and thinking on CPU |
| `granitemoe` | [Granite 3.1 1B-A400M Instruct](docs/architecture/granite.md) with direct chat |
| `llama` | Raw text completion, including the [27 MB TinyStories example](docs/guides/examples.md#cpu-smoke-run) |

The browser sends conversation history for chat models and one prompt at a time for raw completion models. Support depends on the tokenizer, chat template and [tensor types](docs/architecture/k-quants.md). The [CUDA fast path](docs/guides/cuda.md#large-moe-prompts) has additional layout requirements.

## Performance vs. llama.cpp

We timed [Switchyard 1f2b882](https://github.com/gregbuehler/switchyard/commit/1f2b882216f208d1073ed39e3fce6eb2147345a3) and llama.cpp b13729 from the client. Within each pair, both engines used the same GGUF, hardware and C# prompt and produced **identical completion text** after normalizing line endings.

| Workload | Switchyard | llama.cpp |
| --- | ---: | ---: |
| [Coder 30B Q4_K_M · fixed experts](docs/benchmarks/llama-cpp.md#rtx-3080-and-ryzen-7-5800x3d) | 34.42 tok/s | 33.99 tok/s |
| [Coder 30B Q4_K_M · rolling vs. MoE cache](docs/benchmarks/llama-cpp.md#rtx-3080-and-ryzen-7-5800x3d) | 56.12 tok/s | 43.08 tok/s |
| [Qwen3-0.6B Q8_0 · M1 Pro CPU, Q8 activations in Switchyard](docs/benchmarks/llama-cpp.md#m1-pro-cpu) | 88.21 tok/s | 79.42 tok/s |

**Decode** measures 256 steps after the first token. The Coder tests used a Ryzen 7 5800X3D and RTX 3080 with the same GPU expert budget. Fixed placement was close. With dynamic placement, Switchyard’s median decode rate was 30% higher across six runs per configuration. Including startup and loading, median time to the last token was **11.38 s vs. 11.72 s**. The Mac results cover 18 runs per configuration with overlapping ranges.

**[32K repository session](docs/benchmarks/matched-session.md)** · With fixed expert placement and a 2,048-token prefill limit, median time across five runs was **49.78 s for Switchyard** and **41.46 s for llama.cpp**. Both passed all four lookups on every run. Three of the four code reviews differed. The [earlier 31.61 s Switchyard result](docs/benchmarks/repository-session.md#streamed-moe-prefill) used rolling placement and 8,192-token prefill.

## Explore further

- **Build an integration** with [Pi tool calls](docs/guides/coder-tools.md#pi-cli-check), [prompt caching](docs/guides/prompt-cache.md) or [structured JSON](docs/guides/structured-output.md).
- **Tune your machine** with [local benchmarks](docs/guides/tuning.md), [expert placement](docs/guides/placement.md) and [long-context settings](docs/guides/long-context.md).
- **Work on the engine** by following [a request from prompt to token](docs/architecture/runtime.md#from-a-request-to-a-token) or [adding a model family](docs/architecture/adding-models.md).

[Documentation](docs/README.md) · [CLI reference](docs/guides/cli.md) · [Roadmap](docs/roadmap.md) · [Contributing](CONTRIBUTING.md)
