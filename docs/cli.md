# Switchyard CLI design

**Implemented** — Standalone execution by default, explicit service connections, `list`, `inspect`, `run`, `serve`, `remote add/list/remove`, `status`, `top`, `plan`, `bench` and `compare`. See the [runnable examples](../README.md#run-locally). Use `run --chat` for Qwen3 history. CUDA serving is experimental. Downloads and automatic tuning are planned.

## Choose where inference runs

| Command | Who owns the model |
| --- | --- |
| `switchyard run ./models/stories15M-q8_0.gguf "Once upon a time"` | The CLI loads a local file, streams the completion, then exits. |
| `switchyard run coder` | The CLI keeps a local model loaded across interactive prompts. |
| `switchyard serve coder` | A persistent service loads the model and accepts requests. |
| `switchyard run coder --chat --remote my-server` | The service runs the model it exposes as `coder`. The CLI owns the conversation. |
| `switchyard top --remote my-server` | The CLI observes the named service while other clients use it. |

Local `run` works offline without a daemon, even when a service is running. It uses the same generation code as `serve`. Remote `run` uses the [OpenAI-compatible API](http-api.md). It sends the served model ID and history, keeps weights on the server, and reports connection failures without retrying locally.

Use `switchyard remote add my-server https://inference.example` to save a service root under a local name. Accept an explicit service URL with `--remote` as well. Resolve the chat and monitoring paths relative to that root. For loopback-only services on another machine, the CLI can forward each connection over SSH.

```sh
switchyard remote add desktop.local ssh+http://user@desktop.local:8080
switchyard top --remote desktop.local
switchyard status --remote desktop.local --json
```

The URL port is the Switchyard port on the remote loopback interface. The client runs OpenSSH in batch mode using the existing SSH configuration, host keys and credentials. Confirm ordinary key-based SSH and TCP forwarding work first. No persistent tunnel or listening port on the client is needed. The same remote works with `run --remote`. Omit the username to use the SSH configuration.

## Find and run a model

- **Choose a model.** In a terminal, `switchyard run` offers a model picker. `list` shows local names and sizes. `inspect` reads GGUF metadata without loading tensor data and explains known compatibility issues. With an empty library, show how to open an existing GGUF or obtain the [small test model](../README.md#cpu-smoke-run). With `--remote`, populate the picker from the service's `GET /v1/models`.
- **Keep the model warm.** Show load progress and time to ready. Accept independent prompts for a completion model such as TinyStories. For chat, retain history until `/clear` or a model change. Support `/info`, `/context`, `/stats`, `/help` and `/exit`. Ctrl+C during generation cancels the turn and returns to the prompt.
- **Support scripts.** A supplied prompt or piped input runs once. Send generated text to stdout and progress, errors, and optional `--stats` to stderr. Avoid interactive questions when input is redirected. Preserve the existing positional invocation and its output.
- **Grow the library.** Add aliases for existing files without copying weights. Later, support explicit `search` and `pull` from Hugging Face with quantization selection, resumable downloads, and digest verification. Keep downloads opt-in.
- **Plan a run.** As placement support develops, use `hardware` to list available devices and `plan` to preview a model's memory requirements before loading it. Use `bench` to measure a plan and `tune` to compare alternatives under the [benchmark protocol](plan.md#benchmark-protocol).

## Qwen3 chat

`run --chat` uses the [Qwen3 template](../src/Switchyard/QwenTurn.cs) directly or sends unrendered messages to a Switchyard service with `--remote`. Interactive history includes only completed user and assistant pairs. Cancellation, failure or truncation leaves the earlier history intact. Each turn supplies the complete history. The engine can reuse an identical token prefix. Use `/clear` to start over. Without chat or effort options, interactive prompts are independent. A local run then uses the raw prompt while remote runs use the server's template.

## Answer formats and comparisons

Use `run --format integer` or `run --format time` for local direct Qwen chat. With task files, `bench --tasks tests/qwen-formats.json --effort none --constrain` enables the format declared on each turn. See [strict scoring and comparisons](correctness.md) for examples and exit codes.

## Prompt caching

Local interactive chat keeps recent prompt prefixes in RAM. The default is up to 512 distinct positions, capped at 128 MiB of KV and the aggregate context limit. `--prompt-cache N` overrides this limit in tokens. Set it to zero to disable reuse. A one-shot command cannot reuse state across processes. By default, only prompt tokens enter the cache. With an explicit cache budget, `--cache-continuations` can also retain completed direct answers for a compatible template.

Servers and benchmarks default to zero. Set a token budget or use `--prompt-cache-mib N` to budget retained KV by size. `--prompt-cache-entries N` accepts 1–1,024 with an explicit budget, default 16. See [prefix sharing and eviction](prompt-cache.md). Configure [service caching](http-api.md#prompt-caching) on the host. Remote interactive chat sends a fresh `prompt_cache_key` for each conversation. `/clear` drops the local snapshot or rotates the remote key. It cannot erase server memory. Use `--stats` or `top` to see how many prompt tokens were reused.

```sh
switchyard bench --batch-size 1 --activations q8
switchyard bench --batch-size 32 --activations q8
switchyard bench --prompt-cache 512 --activations q8
```

In the final command the warm-up populates the cache. The prefill timer includes restoring and saving prefixes and excludes tokenization and the output projection. Throughput counts newly evaluated positions and is omitted for a complete hit. Task runs keep a separate cache per thinking mode. Draft benchmarks reject caching. See the [comparison and reproduction steps](prefill.md).

## Effort

`--effort` implies chat. The [HTTP field](http-api.md#text-chat) is `reasoning_effort`. Switchyard applies a ceiling to the leading Qwen3 thinking block based on the effective output limit. Increasing the context or adding more history does not independently raise it. A model can finish thinking early and use all remaining tokens for the answer.

| Effort | Share | Thinking limit at 256 output tokens |
| --- | ---: | ---: |
| `none` | 0% | 0 |
| `minimal` | 12.5% | 32 |
| `low` | 25% | 64 |
| `medium` | 50% | 128 |
| `high` | 75% | 192 |
| `xhigh` | 87.5% | 224 |

Chat and task runs default to 256 generated tokens. Round shares down with a minimum of two tokens for the opening and closing markers when thinking is enabled. Nonzero effort needs at least three output tokens. The ceiling controls the block length. The model can still give a long answer or run out of space.

`none` is the chat default. It supplies an empty thinking block in the prompt. With positive effort the engine counts generated markers and any forced transition inside the allowance. Near the limit it commits a short final-answer instruction and the closing marker through the normal token and KV path. Small allowances that cannot spare half their space for the transition use only the closing marker. This follows the budget-control approach in the [Qwen3 technical report](https://arxiv.org/html/2505.09388v1). The instruction is in English. `--stats` reports the block size and time to first visible text.

For compatibility `--thinking off` is direct and `--thinking on` allows thinking up to the full generation limit. Choose one control per request. The percentages are Switchyard policy. They make no assumption about other providers' internal token allocations.

## Sampling

The [sampler](../src/Switchyard/Sampler.cs) belongs to a single session. Local and remote `run` and `bench` accept these options. Direct and thinking columns follow the [Qwen3 recommendations](https://huggingface.co/Qwen/Qwen3-0.6B). An explicit value overrides just that column entry.

| Option | Raw | Direct chat | Thinking chat | Meaning |
| --- | ---: | ---: | ---: | --- |
| `--temperature` | 0 | 0.7 | 0.6 | 0 through 2. Zero chooses the largest adjusted logit and bypasses probability filters. |
| `--top-k` | 0 | 20 | 20 | Retain at most K highest logits. Zero disables the cap. |
| `--min-p` | 0 | 0 | 0 | Retain probabilities at least this fraction of the largest, from 0 through 1. |
| `--top-p` | 1 | 0.8 | 0.95 | Retain the smallest descending prefix covering this probability mass, greater than 0 and at most 1. |
| `--repeat-penalty` | 1 | 1 | 1 | Positive multiplier. Above 1 discourages previously seen token IDs. |
| `--rng` | `dotnet` | `dotnet` | `dotnet` | Use `mt19937` for seeded comparisons with the reference llama.cpp CPU sampler. |
| `--seed` | random | random | random | Signed 32-bit integer, reset per request. Task benchmarks default to 42 per attempt. |

For raw prompts an active probability filter without an explicit temperature selects temperature 1. Repetition applies once per distinct ID across the rendered prompt and generated sequence. Positive logits divide by the penalty and negative logits multiply by it. The sampler then applies top-k, temperature scaling, min-p and top-p in that order. A seed repeats the random draws on the same runtime. Different kernels or weight formats can still change the text.

## Answer benchmarks

`bench --tasks cases.json` alternates direct and unrestricted thinking baselines. Use `--effort LEVEL` to benchmark a single policy. Supply a JSON array of `{"prompt":"...","expected":"..."}` for case-sensitive exact comparison after trimming outer whitespace. For regex tasks replace `expected` with nonempty `matches` and `rejects` string arrays. Only the prompt reaches the model. The answer must be a bare .NET pattern of at most 256 characters. Each test uses `Regex.IsMatch` with non-backtracking execution and a 100 ms timeout. Invalid or unsupported patterns fail. See the [examples](../tests/qwen-tasks.json).

The [24-task quality suite](../tests/qwen-quality.json) adds multi-turn instructions, reasoning, code reading and executable expressions. Each case may specify a `category`. For arithmetic programming tasks use `"integerTests":[[2,3,5],[-1,2,1]]` in place of `expected`. Each triple gives x, y and the expected integer result. The [bounded evaluator](../src/Switchyard/IntegerExpression.cs) accepts up to 256 characters and 256 tests, with integer literals, x, y, parentheses, unary minus and the usual `+ - * / %` precedence. It uses checked 32-bit arithmetic and division toward zero. Invalid expressions fail. Neither code checker launches an external process.

```sh
switchyard bench coder.gguf --tasks tests/qwen-quality.json --effort none --temperature 0 \
  --max-tokens 64 --threads 8 --activations q8 --report quality.json
```

The JSON includes a task file hash, results by category and tokens spent on failed attempts. A `repeatedTail` flag means a visible answer ended in at least four repetitions of a period of 1–128 characters spanning at least 48 characters. This heuristic never stops generation or changes scoring. A valid answer can intentionally repeat.

`--report results.json` creates a new file with settings, counters, verdicts and timings in input order. It omits prompts and generated text. Truncated or unfinished answers always fail. Elapsed time covers chat rendering through scoring, including prefill. Divide all attempts' time and generated tokens by total successes. With no successes the ratios are null. The [model comparison](qwen-quality.md) explains the separate raw sustained decode measurement. Use `--runs N` for raw benchmarks, including [batched draft verification](inference-options.md#multi-token-prediction-and-external-drafts). Task runs reject `--runs` and a positional prompt. With CUDA, `--profile` adds an expert timing summary to the console and report.

See the [workflow format](workflows.md) to measure multi-turn tasks and tool requests. Direct-only models skip the thinking baseline.

## CPU options

Apply these to local `run`, `serve`, `plan` or `bench`. A remote client uses the host's settings. `plan`, `bench`, interactive `/info` and the load log show the resolved settings.

| Option | Default | Behavior |
| --- | --- | --- |
| `--threads N` | Up to 4 | Limit the workers for matrix products and attention to 1 through the logical processor count visible to .NET. Small workloads use fewer workers. |
| `--kernel auto` | Auto | Select `avx2`, ARM64 `neon` or `scalar` for matrix products. Specify one to force it. Unsupported instructions are rejected before loading. |
| `--expert-map FILE` | Off | Read the [selected MoE layers](mixed-precision.md) from a second pinned GGUF. Even `plan` hashes both files. |
| `--weights packed` | Packed | Keep Q8_0, Q3_K, Q4_K, Q5_K and Q6_K matrices in GGUF blocks. `f32` expands them at load time. Existing F32 tensors stay in FP32. |
| `--activations f32` | FP32 | `q8` rounds the input to each packed projection to signed bytes in groups of 32. This can change output and requires a packed projection. |
| `--batch-size N` | 32 | Evaluate 1 to 128 consecutive prompt positions together. Use 1 for serial evaluation. Damped layer loops always run serially. |
| `--prompt-cache auto` | Off | Keep up to one context of positions within 1/64 of the runtime memory limit and 512 MiB. |
| `--cache-continuations` | Off | Reuse [completed direct answers](prompt-cache.md#completed-answers) within the explicit prompt cache budget. |
| `--cuda-kv N` | Off | Reserve the first N positions of Qwen FP32 attention on the GPU, within the combined device weight and KV budget. |
| `--prompt-cache N` | See [prompt caching](#prompt-caching) | Maximum total retained positions. `plan` estimates the additional KV storage. |
| `--kv-cache f32` | FP32 | `f16` stores past keys and values in half the space. Attention still accumulates in FP32. Rounding can change logits. |

[CUDA](cuda.md) is opt-in on NVIDIA hosts. For local `run`, `serve`, `plan` and `bench`, use `--cuda` for automatic placement, `--cuda-device N` to select a device ordinal or `--cuda-mib N` for a positive weight budget. Either option enables CUDA. `plan` previews an explicit weight cap without initializing the device. Load a model to see actual residency. CUDA and Metal cannot be combined. Draft verification stays on CPU.

For MoE models, `--cuda-placement` accepts `round-robin` (default), `contiguous`, `frequency`, `balanced`, `adaptive`, `rolling`, [`prefetch`](placement.md#predictive-prefetch) and [`cost`](placement.md#measured-costs). `adaptive` updates placement between requests. `rolling` can move experts during a long response. `prefetch` predicts near-term demand during decode and reports next-token hits in `bench`, `top` and `status --json`. Use `bench --save-routes FILE` on CPU or CUDA to collect calibration counts for `--cuda-routes FILE`. With an explicit `--cuda-mib` budget, `plan --eval-routes FILE` estimates held-out coverage. See the [placement comparison](placement.md) for a complete experiment. Use `--cuda-graphs` to replay eligible fixed decode projections.

For a scalar matrix reference run `switchyard bench --kernel scalar --threads 1 --weights f32`. The thread count controls CPU work per request. The HTTP host still admits one generation at a time.

## Benchmark diagnostics

For [mixed-precision experiments](mixed-precision.md), use `bench MODEL --expert-map REF --expert-sweep TEXTS --report OUT`. Add `--compare-maps MAP1,MAP2` to score whole selections against the reference on held-out text. Both modes run on CPU. For [forward selection and export](mixed-precision.md#select-and-pack), use `--select-layers N --output MAP.json` on calibration texts and then `pack MODEL --expert-map MAP.json --output NEW.gguf`.

On a raw benchmark, `--profile` records the time between consecutive samples in groups of 64 steps. The first token comes from prefill. The last window can be shorter. The profile includes wall time in attention projections, attention with KV reads and writes, feed-forward blocks and the final vocabulary projection. Sampling and other work are included in overall throughput. A one-token completion has no decode steps. Each window reports the 95th percentile and maximum token gap. For greedy completions, `Tokens` compares every measured token ID with the warm-up and reports the first mismatch, including a length difference.

For [hybrid MoE](sustained-moe.md), `Window` includes the GPU share of expert assignments, kernel count per step, expert submission and wait times, total host-to-device traffic, replacement count and time spent updating placement. On CUDA, `Projection` reports host submissions and waits for projection groups, including the vocabulary head. The QKV wait is part of that total. See [timing boundaries](cuda-decode.md#reading-the-profile). The raw benchmark disables rolling exchanges during warm-up. Use a fresh process for each cold placement trial.

`--metal-output` requires an [optional Apple silicon build](../README.md#experimental-metal-projection) and packed Q8_0 vocabulary weights. It runs that projection on Metal for each sample, with the rest of the model on CPU. Unsupported configurations fail explicitly. Both flags are limited to `bench`.

## Inference controls

Today `plan` and `bench` accept layer skipping and damped repetition on dense Qwen3 and Llama. [`bench` defaults to Qwen3-0.6B Q8_0](../README.md#benchmark-qwen3-06b) when the model name is omitted. The expert-count and speculative flags below are proposals.

Use `plan` to preview an experiment, then compare it against an unmodified `bench` run. These examples assume a model that normally selects eight experts.

```sh
switchyard bench coder
switchyard plan coder --experts 6
switchyard bench coder --experts 6
switchyard bench coder --skip-layers 22,23
switchyard bench coder --loop-layers 22-24 --iterations 2
switchyard bench coder --speculative self --draft-experts 6 --draft-tokens 2
switchyard bench coder --speculative resident --draft-experts 4
```

Print the effective target and draft separately. Mark any altered target as **experimental**. Offer the same controls for local `run` and `serve` after the [evaluation checks](plan.md#optional-inference-experiments). Keep `tune` within the selected target and enabled draft modes. See [defaults and combinations](inference-options.md).

When serving an altered target, require a distinct model ID such as `switchyard serve coder --experts 6 --model-id coder-k6`. A remote client selects it with `switchyard run coder-k6 --remote my-server`. Reject local execution flags on remote requests. Verified drafting retains the target's ID.

## Watch a service

Start the host with `serve --monitor`. The view refreshes once a second and exits on Ctrl+C. It shows process CPU and RAM usage, execution settings and prompt cache counters. The CUDA view includes the device, resident weights and budget, placement policy, expert count, kernel launches and the cumulative share of expert assignments on GPU. That share measures routing decisions over the process lifetime. It does not measure GPU busy time. The live view retries lost connections. Device-wide GPU utilization, interactive settings and stale-data warnings are planned.

For a benchmark, use `bench --monitor` with an optional `--port N` (default 8080). This exposes only the status endpoint on loopback for the lifetime of the benchmark. It identifies the current task, run or [mixed-precision calibration](mixed-precision.md) step. A service and a benchmark need separate ports if running concurrently. Draft benchmarks do not support monitoring.

`switchyard top` observes a local service. `switchyard top --remote my-server` shows the same view from another machine. Neither command starts a server or loads a model. Use `switchyard status --remote my-server --json` for a single machine-readable snapshot.

This example uses simulated values during generation.

```text
Switchyard   my-server                         live   sample age 0.2s
coder   Q4_K_M   CPU + CUDA                    decoding     1/1 slots

  Service CPU     [########....]   66%     Resident RAM    12.4 GiB
  GPU 0 busy      [######......]   51%     Device-wide
  GPU 0 memory    [##########..]   85%     10.2 / 12.0 GiB budget
  Context         [###.........]   25%     4,096 / 16,384 tokens

  Prefill         1,024 tok/s  (last)      First token     3.8 s
  Decode             24 tok/s  (live)      Generated       312 tokens
  MoE on GPU         42% of expert bytes    78% of selections (live)

  [c] effective settings     [q] quit
```

Press **c** to see what the service actually applied. With automatic placement, check how much GPU memory the planner reserved for the KV cache and for experts.

```text
Settings       Requested         Effective
Backend        auto              CPU + CUDA, device 0
CPU threads    auto              12
Context        16384             16384 tokens
KV cache       FP16              FP16, 1.5 GiB reserved on GPU 0
GPU budget     12 GiB            12 GiB
Expert budget  auto              6.4 GiB on GPU 0
Placement      auto              GPU attention, fixed expert split
```

Settings are read-only. Show a reason when the planner changes a requested setting. Press **c** again to return to utilization. Quitting the monitor leaves inference running.

For experiments, include the target's active layers, loop range and pass count, and routed expert count in the settings view. Show the requested and effective draft mode, expert count, proposal limit, and any reason for falling back to ordinary decode. For example, a sampled request can bypass a greedy-only verifier.

### Reading the numbers

- Show loading, warming up, idle, prefill, and decode as distinct states. Separate active measurements from the last completed phase. Time to first token runs from server acceptance to the first committed output token. It excludes client transport.
- Label service CPU as a fraction of available CPU capacity and RAM as process resident bytes. Distinguish device-wide GPU activity from memory allocated by Switchyard against its budget. Count a shared physical memory pool once. Hide inapplicable rows on CPU-only or dense runs. Show unavailable counters as `—`.
- Separate **residency** (fraction of expert weight bytes held on the GPU) from **work** (fraction of routed expert selections executed there during the sample). A placement can keep 42% of the weights on the GPU and still serve 78% of selections there. These fractions help evaluate placement alongside token rate and transfer traffic.
- During speculation show accepted proposals over total proposals, committed tokens per round, and draft and verification times. Count only committed output in decode throughput. Keep draft routes separate from target routes so a resident draft cannot inflate the target's GPU share.

### Status snapshots

`top` and `status` read `GET /switchyard/v1/status` when monitoring is enabled. Chat clients need only the [public inference endpoints](http-api.md#public-surface).

- The service publishes a bounded snapshot with an instance ID, sample time, interval, model ID, phase, slot usage, resource counters, and token rates. For an allowlist of operational settings, include requested values, effective values, and adjustment reasons. Exclude prompts, completions, tool data, file paths, credentials, and raw configuration.
- Sample on the server independently of viewers. Compute live rates over the measured interval and reset them at phase changes. Reading a snapshot must work while the generation slot is busy. Avoid synchronizing GPU work or running inference for a poll.
- Start with a one-second refresh. Mark the last sample stale when updates stop, show its age, and reconnect with backoff. Clear prior measurements on a service restart. Explain denied access or missing monitoring support and leave ordinary remote chat available.

## Acceptance checks

1. Run two local prompts with no server. Observe one model load. Cancel mid-generation and verify the next greedy completion matches a clean run.
2. Run against a server from a client with no weights. Verify model selection, streaming, cancellation, and an explicit failure on disconnect with no local fallback.
3. Watch the same busy service from two clients. Compare `top` and `status --json` for a fixed sample. Verify settings match the active plan and monitoring consumes no generation slot. Compare throughput with monitoring on and off.
4. Exercise CPU-only, missing GPU counters, and shared-memory fixtures. Check stale data, reconnection, denied access, and a restart. Use distinctive test values in prompts, tool calls, paths, and secrets and verify they never appear in a snapshot.
