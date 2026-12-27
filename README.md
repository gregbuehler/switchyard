# Switchyard

Switchyard is a local inference engine written in C# for dense and mixture-of-experts models in GGUF format. Run a model from the terminal or serve an OpenAI-compatible subset of Chat Completions with streaming.

For models larger than VRAM, Switchyard can keep selected projections and experts on one NVIDIA GPU and run the remaining work on the CPU. The full model, active context and workspace must still fit in host memory. CUDA is experimental. The default CPU path needs no GPU libraries or llama.cpp.

## Try it

Install the [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0). From the repository root, build and run the tests. The core tests generate small GGUF files locally.

```sh
dotnet build -c Release
dotnet test -c Release --no-build
```

Use a compatible GGUF you have or [download a small chat model](docs/guides/examples.md#benchmark-qwen3-06b). This example uses a POSIX shell.

```sh
model=models/Qwen3-0.6B-Q8_0.gguf
dotnet run --project src/Switchyard -c Release --no-build -- inspect "$model"
dotnet run --project src/Switchyard -c Release --no-build -- run "$model" --chat
```

Use `plan MODEL` to check tensor shapes and estimate memory before loading weights. For a raw completion, use `run MODEL "Once upon a time"`. See the [CLI guide](docs/guides/cli.md) for model selection, sampling and remote connections.

## Serve a model

```sh
dotnet run --project src/Switchyard -c Release --no-build -- serve "$model" --model-id local --monitor
```

From a second terminal, send a request.

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"Hello!"}],"stream":true}'
```

The server listens on loopback without authentication. It serves one model and accepts one active generation at a time. Clients supply conversation history and execute any tools they choose to allow. See the [HTTP contract](docs/guides/http-api.md) and [remote monitoring](docs/guides/cli.md#watch-a-service).

## Compatibility

| GGUF architecture | Current execution | Conversation support |
| --- | --- | --- |
| `llama` | Dense, SentencePiece with byte fallback | Raw completion, including the TinyStories fixture |
| `qwen3` | Dense, Qwen byte-level BPE | Recognized hybrid templates support reasoning. Tools require a recognized tool template. |
| `qwen3moe` | Normalized top-k routing, separate gate/up/down, no shared experts | Direct chat on the tested Coder template. Hybrid templates use the same checks as dense Qwen3. |

Exact tensor layout, quantization, tokenizer and template matter. Supported tensor types are F32, Q8_0, Q3_K, Q4_K, Q5_K and Q6_K. Other GGUF variants may be incompatible. The optional Apple silicon Metal experiment covers the vocabulary projection in benchmarks.

## Explore

- [Documentation](docs/README.md) covers operation, architecture and the roadmap.
- [CPU and CUDA placement](docs/guides/cuda.md) explains how to divide memory between attention and experts.
- [Benchmarks](docs/benchmarks/README.md) pair throughput with per-task correctness and time per successful answer.
- [Contributing](CONTRIBUTING.md) explains how to run checks and [add a model family](docs/architecture/adding-models.md).
