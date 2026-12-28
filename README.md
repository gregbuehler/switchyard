# Switchyard

Switchyard is a C# inference engine for running GGUF language models locally. Chat in your terminal or serve a model to apps that use the OpenAI Chat Completions API. The CPU engine runs on Windows, Linux and macOS without GPU libraries or llama.cpp.

**Models can be larger than GPU memory.** With [experimental CUDA support](docs/guides/cuda.md), the CPU and one NVIDIA GPU can share the work. In [a Qwen3-Coder 30B test](docs/benchmarks/cuda-windows.md#full-model-on-windows), Switchyard ran a 16.75 GiB model with a 6 GiB budget for GPU weights. System RAM still needs to hold the full model, context and working buffers.

## Quickstart

With the [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0) installed, build the CLI and download [Qwen3-0.6B](docs/benchmarks/methodology.md#reference-artifacts) (610 MiB). Chat runs offline on your CPU.

In Windows PowerShell, use `curl.exe` and put the download command on one line without the `\`.

```sh
git clone https://github.com/gregbuehler/switchyard.git
cd switchyard
dotnet publish src/Switchyard -c Release --self-contained true -o bin

curl -fL --create-dirs -o models/Qwen3-0.6B-Q8_0.gguf \
  https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf

./bin/Switchyard run Qwen3-0.6B-Q8_0 --chat
```

Once the model loads, try these three lines.

```text
What does a railway switch do? Answer in one sentence.
/stats
Explain that to a five-year-old.
```

After the second reply, you’ll see how long it took to start answering and how many prompt tokens Switchyard reused. Type `/clear` to start over or `/exit` to quit.

## Connect an app

Exit chat, then serve the same model.

```sh
./bin/Switchyard serve Qwen3-0.6B-Q8_0 --model-id local --monitor
```

Set your client’s **base URL** to `http://127.0.0.1:8080/v1` and **model** to `local`. To watch requests, run `./bin/Switchyard top` in a second terminal.

The server listens on loopback without authentication and handles one generation at a time. See the [supported API subset](docs/guides/http-api.md) for streaming, conversation history and tool calls.

## Compatibility

| GGUF architecture | What you can run |
| --- | --- |
| `qwen3` | Dense models with chat, reasoning effort and tool calls on supported templates |
| `qwen3moe` | [Mixture-of-experts models](docs/architecture/moe.md) including Qwen3-Coder 30B, with [direct chat and function calls](docs/guides/coder-tools.md) |
| `granitemoe` | [Granite 3.1 1B-A400M Instruct](docs/architecture/granite.md) with direct chat and eight active experts per layer |
| `llama` | Raw text completion with SentencePiece and byte fallback, including the [27 MB TinyStories example](docs/guides/examples.md#cpu-smoke-run) |

**Have your own GGUF?** Substitute its path below to check chat features and estimate memory before loading the weights.

```sh
./bin/Switchyard inspect models/Qwen3-0.6B-Q8_0.gguf
./bin/Switchyard plan models/Qwen3-0.6B-Q8_0.gguf
```

Compatibility depends on the tensor layout and tokenizer. Supported types are `F32`, `Q8_0` and [`Q3_K` through `Q6_K`](docs/architecture/k-quants.md).

## Performance vs. llama.cpp

Both engines generated 257 tokens from the same 37-token C# prompt. Each row compares **decode speed** on the same GGUF, excluding load time and prompt processing.

| Model and hardware | Switchyard (tok/s) | llama.cpp b13729 (tok/s) |
| --- | --- | --- |
| [Qwen3-0.6B Q8_0 · M1 Pro CPU](docs/benchmarks/llama-cpp.md#m1-pro-cpu) | 63.19 default · 108.87 Q8 activations | 94.09 FP32 KV · 98.24 FP16 KV |
| [Qwen3-Coder 30B Q4_K_M · RTX 3080 + Ryzen 7 5800X3D](docs/benchmarks/llama-cpp.md#rtx-3080-and-ryzen-7-5800x3d) | 26.05 round-robin · 35.78 rolling | 30.16 fixed split |

On the Mac, `--activations q8` matched llama.cpp’s text after trimming whitespace. The default FP32 output differed. The earlier Windows runs used about 6 GiB of GPU weights per engine and Q8 activations in Switchyard.

Results are medians of eight Mac runs or three Windows runs, except round-robin (one run). Switchyard includes sampling in decode time. llama.cpp times it separately. [Methods and raw CPU timings](docs/benchmarks/llama-cpp.md)

## Explore further

- **Run a larger model.** Set a [GPU memory budget](docs/guides/cuda.md) and choose [which experts stay on the GPU](docs/guides/placement.md).
- **Tune a conversation.** Set a [reasoning budget](docs/guides/cli.md#effort) or [reuse prompt history](docs/guides/prompt-cache.md).
- **Generate JSON.** [Constrain output to a schema](docs/guides/structured-output.md) in the CLI or over HTTP.
- **Tune for your machine.** [Benchmark and save settings](docs/guides/tuning.md) or [reduce long-context memory](docs/guides/long-context.md).
- **Measure performance.** Compare [time per correct answer](docs/benchmarks/README.md) alongside token throughput.
- **Work on the engine.** Follow [a request from prompt to token](docs/architecture/runtime.md#from-a-request-to-a-token) or [add a model family](docs/architecture/adding-models.md).

[All documentation](docs/README.md) · [CLI reference](docs/guides/cli.md) · [Roadmap](docs/roadmap.md) · [Contributing](CONTRIBUTING.md)
