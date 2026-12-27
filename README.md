# Switchyard

Switchyard is a C# inference engine for local models. Run dense and mixture-of-experts GGUFs on CPU, offload selected weights to NVIDIA GPUs, or serve streaming Chat Completions over HTTP. The [experimental CUDA backend](docs/cuda.md) can split a model across host RAM and VRAM.

- [Runtime design](docs/design.md) covers the headless service, model support, and how context length affects expert placement.
- [CLI design](docs/cli.md) describes standalone and remote inference, model selection, and `switchyard top`.
- [Optional inference controls](docs/inference-options.md) explains which experiments change model behavior and how to verify cheaper drafts with the full model.
- [HTTP API proposal](docs/http-api.md) defines model discovery, chat, streaming, and model-dependent function calling.
- [Implementation plan](docs/plan.md) covers service compatibility, CPU and GPU execution, and performance evaluation.
- [Correctness and speed](docs/correctness.md) pairs strict task scoring with CPU and CUDA benchmarks and an independent llama.cpp reference.
- [MoE performance](docs/moe-performance.md) compares prefill, decode and time per correct answer across CPU and CUDA placements.
- [Sustained MoE decode](docs/sustained-moe.md) tracks placement, transfer costs and token latency over longer responses.
- [CUDA decode measurements](docs/cuda-decode.md) compare projection and synchronization changes with the previous build and llama.cpp.
- [Mixed-precision experts](docs/mixed-precision.md) explains how to calibrate a second GGUF and measure the effect of changing selected layers.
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

### Install on Apple silicon

From the repo root in a fresh shell, publish a self-contained client with the optional Metal bridge. The same executable runs models locally. This example assumes `~/.local/bin` is on your PATH and `switchyard` is available as a new command name.

```sh
build="$HOME/.local/share/switchyard/builds/$(git rev-parse --short HEAD)"
mkdir -p "$HOME/.local/bin"
dotnet publish src/Switchyard -c Release -r osx-arm64 --self-contained true \
  -p:PublishSingleFile=true -p:EnableMetal=true -o "$build"
ln -s "$build/Switchyard" "$HOME/.local/bin/switchyard"
switchyard --help
```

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

Set `stream` to false and omit `stream_options` for a single JSON response. The [Chat Completions endpoint](docs/http-api.md) accepts one raw user message for TinyStories or full text history for a supported Qwen3 chat model. The client supplies history on each request. Concurrent generation requests return `429`. [Function calls](docs/http-api.md#function-calling) are available on supported Qwen3 hybrid chat templates. The Qwen3-Coder adapter currently handles direct text chat.

The CLI accepts service root URLs or names saved in `~/.switchyard/remotes.json`. A remote client needs no weights. The monitor reports CPU, resident RAM, phase, token counts, first-token latency, and decode rate. Press Ctrl+C to leave it.

```sh
switchyard remote add my-server http://127.0.0.1:8080
switchyard run stories15m "Once upon a time" --remote my-server
switchyard status --remote my-server --json
switchyard top --remote my-server
```

To watch a loopback service over [SSH](docs/cli.md#watch-a-service), save a remote with `switchyard remote add desktop.local ssh+http://user@desktop.local:8080`, then run `switchyard top --remote desktop.local`. Use `bench --monitor` to follow a benchmark on the same status endpoint.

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

`plan` reads metadata and estimates weight storage and KV bytes per position. `bench` uses the raw prompt `Once upon a time` by default, with no chat template. It runs one warm-up and five timed greedy completions. It reports median prefill time, first-token latency, decode tokens/s, total time and the p95 inter-token gap. Layer IDs are zero-based, ranges are inclusive, and iterations count total damped passes. Skipping and looping can change the text. They are available only in `plan` and `bench`.

Local `run`, `serve`, `plan` and `bench` accept the same [CPU options](docs/cli.md#cpu-options). Switchyard selects AVX2, ARM64 NEON or scalar matrix kernels automatically, uses up to four threads by default, and keeps Q8_0 and [K-quant matrices](docs/k-quants.md) packed. Activations default to FP32. **`--activations q8` is approximate** and can change the next token. Set CPU options on the host for remote runs.

KV history defaults to FP32. `--kv-cache f16` halves history storage and can change the output. The [sustained decode measurements](docs/sustained-decode.md) compare both modes. `bench --profile` reports timing by stage for each group of 64 decode steps. Generating 513 tokens gives eight full windows if the model reaches the limit.

### Packed MoE and CUDA

```sh
model=models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf
switchyard inspect "$model"
switchyard plan "$model" --cuda-mib 4096
switchyard bench "$model" --cuda-mib 4096 --activations q8 --max-tokens 32 --profile
switchyard serve "$model" --cuda --model-id coder --prompt-cache-mib 256 --monitor
```

The [Qwen3MoE runner](docs/moe.md) groups routed tokens by expert. All weights must fit in host memory. Use `--cuda` for automatic placement, `--cuda-mib N` to cap the GPU weight copy, or omit both for CPU execution. CUDA kernels ship with the executable. See [requirements, measurements and limitations](docs/cuda.md).

Experimental [mixed precision](docs/mixed-precision.md) uses `--expert-map FILE` to take the routed weights of selected layers from a second GGUF. `bench --expert-sweep` measures sensitivity on CPU. A map changes the served model ID and requires both pinned files. [Select and pack](docs/mixed-precision.md#select-and-pack) writes one standalone GGUF for deployment. Use the [quality suite](tests/qwen-quality.json) to compare time and generated tokens per success.

The default rotates expert IDs across layers. To try [placement based on routing frequency](docs/placement.md), collect counts on representative prompts and test a separate workload. Use a fresh path for each trace. `--cuda-graphs` independently enables replay of fixed decode projections.

```sh
switchyard bench "$model" "Write a C# iterator for even numbers." --activations q8 --runs 1 --save-routes train.json
switchyard bench "$model" "Write a C# binary search." --activations q8 --cuda-mib 4096 \
  --cuda-placement balanced --cuda-routes train.json --profile
```

For mixed expert formats, [measure CPU and CUDA costs](docs/placement.md#measured-costs) with `bench --measure-costs FILE` and try `--cuda-placement cost` with a routing trace. For longer responses, try `--cuda-placement rolling` with or without a trace. Switchyard can move frequently selected experts into existing GPU slots during generation. Experimental [`--cuda-placement prefetch`](docs/placement.md#predictive-prefetch) predicts next-token demand and uploads experts on a separate stream. Use `--profile` to compare transfer costs, latency and the fraction of expert selections handled by the GPU [over time](docs/sustained-moe.md).

### Prompt caching

Switchyard processes up to 32 prompt tokens together. Local interactive `run --chat` also reuses the longest matching token prefix from retained prompts. Use `--stats` to see the hit count and `/clear` to discard local history and cached state.

```sh
switchyard plan Qwen3-0.6B-Q8_0 --prompt-cache 1024
switchyard serve Qwen3-0.6B-Q8_0 --model-id qwen --prompt-cache 1024 --monitor
```

Server caching is opt-in. Use it on a trusted host. The [in-memory cache](docs/prompt-cache.md) shares prefix pages across up to 16 prompts by default. The token budget applies across all retained prompts. Each request still supplies its full history. See [cache controls and usage](docs/http-api.md#prompt-caching) and [measurements against llama.cpp](docs/prefill.md).

For eligible Qwen models, `--cuda-kv 512` moves attention for the first 512 positions onto CUDA and counts the mirror against the same GPU budget. The [device attention measurements](docs/correctness.md#device-attention) show the trade-off with expert residency.

### Qwen3 thinking and answer quality

Use `run --chat` to keep a conversation open locally or remotely. Type `/clear` to reset history. Chat defaults to direct answers. `--effort` implies chat and caps thinking as a [share of the output limit](docs/cli.md#effort). Low, medium and high allow a quarter, half and three quarters respectively. `--stats` reports the thinking tokens and time to first visible text.

```sh
switchyard run Qwen3-0.6B-Q8_0 --chat --stats
switchyard run Qwen3-0.6B-Q8_0 "What is 17 times 23?" --effort none --stats
switchyard run Qwen3-0.6B-Q8_0 "What is 17 times 23?" --effort medium --max-tokens 256 --stats
switchyard serve Qwen3-0.6B-Q8_0 --model-id qwen
# In another terminal
switchyard run qwen --effort low --remote http://127.0.0.1:8080 --seed 42
switchyard bench --tasks tests/qwen-tasks.json --effort low --activations q8 --max-tokens 128 --report results.json
```

Use `switchyard compare baseline.json candidate.json` to compare two task reports, identify lost passes and see time per strict success. [Numeric formats](docs/correctness.md#constrained-answers) are opt-in for local chat and annotated benchmarks.

`bench --tasks` scores [exact answers and executable regex tests](tests/qwen-tasks.json). Omit `--effort` to compare the direct and unrestricted thinking baselines. It reports correct answers per minute, elapsed time and tokens per correct answer, including failed attempts. `--report` writes per-task metrics to a new JSON file. See the [four-model results](docs/qwen-quality.md) and [earlier greedy measurements](docs/attention.md#time-and-tokens-per-correct-answer).

Chat and task runs use [Qwen3 sampling defaults](docs/cli.md#sampling) and a shared 256-token budget for thinking and answering. Override with `--temperature 0` for greedy output. Local `run` without chat and raw `bench` still default to greedy completion with 24 tokens. The HTTP host applies the supported Qwen3 template automatically.

### Multi-turn and function benchmarks

```sh
switchyard bench --tasks tests/qwen-workflows.json --effort none --temperature 0 \
  --max-tokens 64 --prompt-cache 512 --activations q8 --report workflows.json
```

The [workflow benchmark](docs/workflows.md) grades whole conversations, checks tool arguments, supplies fixed results and charges all attempts to time per success.

### Experimental draft benchmark

With two GGUFs sharing the same token IDs, measure how many draft tokens the greedy target accepts. The [batched verifier](docs/inference-options.md#multi-token-prediction-and-external-drafts) checks every emitted ID against a target-only run. This experiment does extra CPU work and stays out of serving.

```sh
switchyard bench Qwen3-1.7B-Q8_0 --draft-model Qwen3-0.6B-Q8_0 --draft-tokens 2 --max-tokens 64 --activations q8
```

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

The .NET 10 runner uses the ASP.NET Core shared framework and C# CPU kernels. It supports a subset of little-endian GGUF v3 Llama (SentencePiece), Qwen3 and Qwen3MoE (byte-level BPE) models with F32, Q8_0 and [Q3_K, Q4_K, Q5_K and Q6_K](docs/k-quants.md) tensors.
