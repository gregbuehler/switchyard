# Switchyard

Switchyard is a C# inference engine for local models. The goal is to serve an OpenAI-compatible chat API on a range of machines, including systems where the model exceeds GPU memory. The current .NET 10 CLI runs a small GGUF model on CPU.

- [Runtime design](docs/design.md) covers the headless service, model support, and how context length affects expert placement.
- [CLI design](docs/cli.md) describes standalone and remote inference, model selection, and the proposed `switchyard top` monitor.
- [Optional inference controls](docs/inference-options.md) explains which experiments change model behavior and how to verify cheaper drafts with the full model.
- [HTTP API proposal](docs/http-api.md) defines model discovery, chat, streaming, and model-dependent function calling.
- [Implementation plan](docs/plan.md) covers service compatibility, CPU and GPU execution, and performance evaluation.
- [MoE inference survey](docs/moe-survey.md) compares how engines handle models larger than GPU memory and identifies experiments for Switchyard.

## CPU smoke run

Install the [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0). The following example uses a POSIX shell and curl from the repository root.

```sh
mkdir -p models
curl -fL https://huggingface.co/ggml-org/tiny-llamas/resolve/99dd1a73db5a37100bd4ae633f4cfce6560e1567/stories15M-q8_0.gguf \
  -o models/stories15M-q8_0.gguf
dotnet run --project src/Switchyard -c Release -- \
  models/stories15M-q8_0.gguf "Once upon a time" 24
```

The CLI should print this continuation.

```text
, there was a little girl named Lily. She loved to play outside in the sunshine. One day,
```

The [TinyStories fixture](https://huggingface.co/ggml-org/tiny-llamas/blob/main/stories15M-q8_0.gguf) is about 27 MB and lives under the ignored `models/` directory. After the download, generation runs offline. The CLI prints the completion only and uses greedy decoding. The optional final argument sets the maximum number of generated tokens and defaults to 24.

The runner implements little-endian GGUF v3 loading, the Llama SentencePiece vocabulary, a CPU transformer forward pass with a KV cache, and greedy generation in C# without external packages. It accepts F32 and Q8_0 weights and expands Q8_0 weights to FP32 at load time. This path is intended for the TinyStories smoke fixture. MoE routing and CUDA execution are future milestones.
