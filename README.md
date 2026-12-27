# Switchyard

Switchyard is a C# local inference engine in development for running models across CPUs and GPUs on consumer hardware. The current CPU runner validates GGUF loading and inference on Apple Silicon. See the [design document](docs/design.md) for the headless service and hybrid MoE milestones.

## Apple Silicon smoke run

Install the [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0), then run these commands from the repository root:

```sh
mkdir -p models
curl -fL https://huggingface.co/ggml-org/tiny-llamas/resolve/99dd1a73db5a37100bd4ae633f4cfce6560e1567/stories15M-q8_0.gguf \
  -o models/stories15M-q8_0.gguf
dotnet run --project src/Switchyard -c Release -- \
  models/stories15M-q8_0.gguf "Once upon a time" 24
```

Expected completion:

```text
, there was a little girl named Lily. She loved to play outside in the sunshine. One day,
```

The [TinyStories fixture](https://huggingface.co/ggml-org/tiny-llamas/blob/main/stories15M-q8_0.gguf) is about 27 MB and lives under the ignored `models/` directory. After the download, generation runs offline. The CLI prints the completion only and uses greedy decoding. The optional final argument sets the maximum number of generated tokens and defaults to 24.

The runner implements little-endian GGUF v3 loading, the Llama SentencePiece vocabulary, a CPU transformer forward pass with a KV cache, and greedy generation in C# without external packages. It accepts F32 and Q8_0 weights and expands Q8_0 weights to FP32 at load time. This path is intended for the TinyStories smoke fixture. MoE routing and CUDA execution are future milestones.
