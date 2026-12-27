# Switchyard

Switchyard is a C# inference engine for local models. Run a small GGUF on CPU, keep it loaded for interactive prompts, or serve completions over HTTP. The longer-term goal is to serve MoE models larger than GPU memory.

- [Runtime design](docs/design.md) covers the headless service, model support, and how context length affects expert placement.
- [CLI design](docs/cli.md) describes standalone and remote inference, model selection, and `switchyard top`.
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

The [TinyStories fixture](https://huggingface.co/ggml-org/tiny-llamas/blob/main/stories15M-q8_0.gguf) is about 27 MB. After the download, generation runs offline. TinyStories completes text with a 128-token context. Each prompt starts fresh. The positional command prints only the continuation and defaults to 24 generated tokens.

## Run locally

The smoke run builds the CLI. For the following examples define a shortcut in each terminal from the repository root.

```sh
switchyard() { dotnet src/Switchyard/bin/Release/net10.0/Switchyard.dll "$@"; }

switchyard list
switchyard inspect stories15M-q8_0
switchyard run stories15M-q8_0 "The little dog" --max-tokens 12 --stats
printf 'Once upon a time' | switchyard run stories15M-q8_0
switchyard run
```

`run` accepts a file path or a name from `./models`. Without a name it selects the only available model or presents a picker. With a terminal and no prompt, type a line to generate. Try `/info`, `/stats`, `/help`, or `/exit`. Ctrl+C interrupts generation and keeps the weights loaded. Progress and stats go to stderr.

## Serve and observe

```sh
switchyard serve stories15M-q8_0 --model-id stories15m --monitor
```

This starts one model on `127.0.0.1:8080`. Choose another port with `--port`. Monitoring is optional. The current host binds to loopback and has no authentication. In a second terminal, try a request.

```sh
curl -sS http://127.0.0.1:8080/v1/models
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"stories15m","messages":[{"role":"user","content":"Once upon a time"}],"temperature":0,"stream":true,"stream_options":{"include_usage":true}}'
```

Set `stream` to false and omit `stream_options` for a single JSON response. This is a [limited Chat Completions endpoint](docs/http-api.md) for one user message, greedy decoding and text stops. Concurrent generation requests return `429`. Multi-turn chat, tool use, sampling, MoE, and GPU execution are future work.

The CLI accepts service root URLs or names saved in `~/.switchyard/remotes.json`. A remote client needs no weights. The monitor reports CPU, resident RAM, phase, token counts, first-token latency, and decode rate. Press Ctrl+C to leave it.

```sh
switchyard remote add my-server http://127.0.0.1:8080
switchyard run stories15m "Once upon a time" --remote my-server
switchyard status --remote my-server --json
switchyard top --remote my-server
```

## Benchmark Qwen3-0.6B

`bench` defaults to the [Qwen3-0.6B Q8_0 fixture](docs/plan.md#reference-artifacts). Download the pinned model once. The file is about 610 MiB. Packed weights occupy 604 MiB in memory, plus tokenizer, scratch and KV memory. Expanding weights to FP32 uses 2.22 GiB for weights alone.

```sh
mkdir -p models
curl -fL https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf \
  -o models/Qwen3-0.6B-Q8_0.gguf
dotnet run --project src/Switchyard -c Release -- bench
```

See the [paired attention and answer benchmarks](docs/attention.md), the [Apple silicon comparison with llama.cpp CPU and Metal](docs/apple-silicon.md), the [Ryzen and M1 Pro CPU comparison](docs/decode-comparison.md), the [initial packed kernel measurements](docs/cpu-comparison.md) and the [earlier layer experiments](docs/qwen3-cpu.md). Use the [CLI shortcut](#run-locally) for subsequent runs.

```sh
switchyard plan Qwen3-0.6B-Q8_0
switchyard bench --threads 1
switchyard bench --threads 4 --weights f32
switchyard bench --threads 4 --activations q8
switchyard plan Qwen3-0.6B-Q8_0 --kv-cache f16
switchyard bench --activations q8 --kv-cache f16 --max-tokens 513 --profile
switchyard bench --skip-layers 2
switchyard bench --loop-layers 2-3 --iterations 2
switchyard bench Qwen3-0.6B-Q8_0 "The capital of France is" --max-tokens 24
```

`plan` reads metadata and estimates weight storage and KV bytes per position. `bench` uses the raw prompt `Once upon a time` by default, with no chat template. It runs one warm-up and five timed greedy completions. It reports median first-token latency, decode tokens/s, total time and the p95 inter-token gap. Layer IDs are zero-based, ranges are inclusive, and iterations count total damped passes. Skipping and looping can change the text. They are available only in `plan` and `bench`.

Local `run`, `serve`, `plan` and `bench` accept the same [CPU options](docs/cli.md#cpu-options). Switchyard selects AVX2, ARM64 NEON or scalar matrix kernels automatically, uses up to four threads, and keeps Q8_0 matrices packed. Activations default to FP32. **`--activations q8` is approximate** and can change the next token. Set CPU options on the host for remote runs.

KV history defaults to FP32. `--kv-cache f16` halves history storage and can change the output. The [sustained decode measurements](docs/sustained-decode.md) compare both modes. `bench --profile` reports timing by stage for each group of 64 decode steps. Generating 513 tokens gives eight full windows if the model reaches the limit.

### Qwen3 thinking and answer quality

Use `--thinking off` for a direct reply or `--thinking on` to let Qwen3 generate a thinking block before the answer. Both apply the single-turn chat template. Each local prompt starts a fresh turn. The CLI prints the answer and counts the thinking block against the output limit. `--stats` reports the block size and time to the first answer text.

```sh
switchyard run Qwen3-0.6B-Q8_0 "What is 17 times 23?" --thinking off --stats
switchyard run Qwen3-0.6B-Q8_0 "What is 17 times 23?" --thinking on --max-tokens 1024 --stats
switchyard bench --tasks tests/qwen-answers.json --activations q8 --max-tokens 256
```

`bench --tasks` compares both modes on the same [prompts and exact answers](tests/qwen-answers.json). It reports successes, truncations, elapsed time and generated tokens per correct answer. Failed attempts count toward the cost. See the [results and scoring rules](docs/attention.md#time-and-tokens-per-correct-answer).

`--thinking` and `--tasks` default to 256 generated tokens and require a Qwen3 GGUF with a switchable thinking template. Switchyard uses greedy decoding. [Qwen recommends sampling for thinking](https://huggingface.co/Qwen/Qwen3-0.6B#enable_thinkingtrue). Ordinary `run`, the HTTP service and `run --remote` still use raw prompts and default to 24 tokens.

### Experimental Metal projection

On Apple silicon with the macOS SDK and Clang, build the optional bridge and run a benchmark from the repo root.

```sh
dotnet build -c Release -p:EnableMetal=true
dotnet src/Switchyard/bin/Release/net10.0/Switchyard.dll bench --metal-output --activations q8 --max-tokens 513 --profile
```

Only the final packed Q8_0 vocabulary projection runs on the GPU. The benchmark prints the device and extra weight storage. Omit `--metal-output` for the CPU comparison. The regular build, `run` and `serve` need no Metal toolchain or native bridge.

## Test

```sh
dotnet test -c Release
python3 tests/smoke.py
```

The .NET tests use a tiny generated GGUF. When the downloaded fixtures are present they also check TinyStories continuations and Qwen3 tokenization, greedy tokens, and selected logits. The Python 3.9+ smoke test uses the standard library, the Release build, and TinyStories. It starts its own server on an ephemeral port and checks streaming, busy responses, cancellation, and recovery.

The .NET 10 runner uses the ASP.NET Core shared framework and C# CPU kernels. It supports a subset of little-endian GGUF v3 dense Llama (SentencePiece) and Qwen3 (byte-level BPE) models with F32 and Q8_0 tensors.
