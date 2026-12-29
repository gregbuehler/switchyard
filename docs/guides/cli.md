# Command line

Use `switchyard --version` to check the active [installation](installation.md) and `switchyard --help` to list commands and flags. The [examples](examples.md) show how to run the CLI from source.

## Choose where inference runs

| Command | Who owns the model |
| --- | --- |
| `switchyard run ./models/stories15M-q8_0.gguf "Once upon a time"` | The CLI loads a local file, streams the completion, then exits. |
| `switchyard run coder` | The CLI keeps a local model loaded across interactive prompts. |
| `switchyard serve coder` | A persistent service loads the model and accepts requests. |
| `switchyard run coder --chat --remote my-server` | The service runs the model it exposes as `coder`. The CLI owns the conversation. |
| `switchyard top --remote my-server` | The CLI observes the named service while other clients use it. |

Local `run` works offline without a daemon, even when a service is running. It uses the same generation code as `serve`. Remote `run` uses the [OpenAI-compatible API](http-api.md). It sends the served model ID and history, keeps weights on the server, and reports connection failures without retrying locally.

Use `switchyard remote add my-server https://inference.example` to save a service root under a local name. You can also pass a service URL directly with `--remote`. The client resolves chat and monitoring paths relative to that root. For loopback-only services on another machine, the CLI can forward each connection over SSH.

```sh
switchyard remote add desktop.local ssh+http://user@desktop.local:8080
switchyard top --remote desktop.local
switchyard status --remote desktop.local --json
```

The URL port is the Switchyard port on the remote loopback interface. The client runs OpenSSH in batch mode using the existing SSH configuration, host keys and credentials. Confirm ordinary key-based SSH and TCP forwarding work first. No persistent tunnel or listening port on the client is needed. The same remote works with `run --remote`. Omit the username to use the SSH configuration.

## Download from Hugging Face

Search public GGUF repositories by name. Use `--list` to see the available files and sizes before downloading weights.

```sh
switchyard search Qwen3-0.6B --limit 5
switchyard pull unsloth/Qwen3-0.6B-GGUF --list
switchyard pull unsloth/Qwen3-0.6B-GGUF --quant Q4_K_M
switchyard list
switchyard inspect Qwen3-0.6B-Q4_K_M
```

`search` requests up to 10 repositories by default, sorted by downloads. Set `--limit` from 1 to 50. Results can include architectures and tensor types that Switchyard cannot run. Check [compatibility](../../README.md#compatibility) and the publisher’s model license before pulling.

- If there’s one eligible file, `switchyard pull owner/repo` downloads it. With multiple files, it lists choices and exits. Rerun it with a selection.
- `--quant Q4_K_M` matches a filename suffix, ignoring case. For an exact choice, use `--file Qwen3-0.6B-Q4_K_M.gguf` or the full path shown by `--list`, including any subdirectory.
- `--revision` accepts a branch, tag or full commit ID. The [quickstart](../../README.md#quickstart) pins a commit. Without this flag, Switchyard resolves the default branch.

`pull` writes the filename under `./models` in the current directory. It checks the size, SHA-256 and GGUF v3 header before making the file available. Repeat pulls verify and reuse matching files. A name collision leaves the existing file intact. Ctrl+C discards the partial download. The final path goes to stdout and progress goes to stderr.

These commands use anonymous access to Hugging Face. Gated repositories, split GGUFs and multimodal projectors are excluded. After a pull, local `list`, `inspect`, `run` and `serve` work offline.

## Find and run a model

- `tune MODEL [PROMPT]` measures greedy inference and [saves a local profile](tuning.md). Add `--tuned` to local `plan`, `run`, `serve` or `bench` to apply it. Approximate activations require a separate `--activations q8`.
- `serve MODEL --queue-size N` allows [up to N requests to wait](http-api.md#request-queue) behind one active generation. The default is zero.
- `bench` without a model prefers the Qwen3-0.6B Q8_0 reference fixture if installed. Otherwise it uses the same model selection as `run`. Specify a path to make scripts reproducible.
- `list` scans `./models` for GGUF files. Pass an exact path to use a file elsewhere. `inspect MODEL` shows the architecture ID, tokenizer and detected chat capabilities. `plan MODEL` checks tensor shapes and estimates storage.
- `run MODEL PROMPT` generates a single completion. Omit the prompt for a terminal session or pipe text on stdin. Omit the model to use the only available file or choose from a terminal picker.
- Type `/info`, `/stats`, `/help` or `/exit` during an interactive session. Ctrl+C cancels the current request. The model stays loaded. Generated text goes to stdout and progress to stderr.

## Chat

`run --chat` uses the loaded model’s [chat template](../../src/Switchyard/Chat/ChatTemplate.cs) or sends unrendered messages to a Switchyard service with `--remote`. Interactive history includes only completed user and assistant pairs. Cancellation, failure or truncation leaves the earlier history intact. Each turn supplies the complete history. The engine can reuse an identical token prefix. Use `/clear` to start over. Without chat or effort options, interactive prompts are independent. A local run then uses the raw prompt while remote runs use the server's template.

## Answer formats and comparisons

Use `bench MODEL --fidelity capture.bin --report scores.json` to [compare predictions against a fixed reference](../benchmarks/fidelity.md). This mode takes local execution options and a new report path. The [numerical comparison script](../../tests/fidelity/compare.py) compares runs against the same capture.

Use `run MODEL PROMPT --json-schema FILE` to [generate structured JSON](structured-output.md) locally with direct chat. This option also works with a local interactive session.

Use `run --format integer` or `run --format time` for local direct Qwen chat. With task files, `bench --tasks tests/qwen-formats.json --effort none --constrain` enables the format declared on each turn. See [strict scoring and comparisons](../benchmarks/correctness.md) for examples and exit codes.

## Prompt caching

Local interactive chat keeps recent prompt prefixes in RAM. The default is up to 512 distinct positions, capped at 128 MiB of KV and the aggregate context limit. `--prompt-cache N` overrides this limit in tokens. Set it to zero to disable reuse. A one-shot command cannot reuse state across processes. By default, only prompt tokens enter the cache. With an explicit cache budget, `--cache-continuations` can also retain completed direct answers for a compatible template.

Servers and benchmarks default to zero. Set a token budget or use `--prompt-cache-mib N` to budget retained KV by size. `--prompt-cache-entries N` accepts 1–1,024 with an explicit budget, default 16. See [prefix sharing and eviction](prompt-cache.md). Configure [service caching](http-api.md#prompt-caching) on the host. Remote interactive chat sends a fresh `prompt_cache_key` for each conversation. `/clear` drops the local snapshot or rotates the remote key. It cannot erase server memory. Use `--stats` or `top` to see how many prompt tokens were reused.

```sh
switchyard bench --batch-size 1 --activations q8
switchyard bench --batch-size 32 --activations q8
switchyard bench --prompt-cache 512 --activations q8
```

In the final command the warm-up populates the cache. The prefill timer includes restoring and saving prefixes and excludes tokenization and the output projection. Throughput counts newly evaluated positions and is omitted for a complete hit. Task runs keep a separate cache per thinking mode. Draft benchmarks reject caching. See the [comparison and reproduction steps](../benchmarks/archive/prefill.md).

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

`none` is the chat default. Hybrid Qwen3 templates supply an empty thinking block. The direct Coder and Granite templates start at the assistant marker and reject positive effort. With positive effort the engine counts generated markers and any forced transition inside the allowance. Near the limit it commits a short final-answer instruction and the closing marker through the normal token and KV path. Small allowances that cannot spare half their space for the transition use only the closing marker. This follows the budget-control approach in the [Qwen3 technical report](https://arxiv.org/html/2505.09388v1). The instruction is in English. `--stats` reports the block size and time to first visible text.

For compatibility `--thinking off` is direct and `--thinking on` allows thinking up to the full generation limit. Choose one control per request. The percentages are Switchyard policy. They make no assumption about other providers' internal token allocations.

## Sampling

The [sampler](../../src/Switchyard/Runtime/Sampler.cs) belongs to a single session. Local and remote `run` and `bench` accept these options. Direct and thinking columns follow the [Qwen3 recommendations](https://huggingface.co/Qwen/Qwen3-0.6B). An explicit value overrides just that column entry. Granite direct chat defaults to greedy selection.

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

`bench --tasks cases.json` alternates direct and unrestricted thinking baselines. Use `--effort LEVEL` to benchmark a single policy. Supply a JSON array of `{"prompt":"...","expected":"..."}` for case-sensitive exact comparison after trimming outer whitespace. For regex tasks replace `expected` with nonempty `matches` and `rejects` string arrays. Only the prompt reaches the model. The answer must be a bare .NET pattern of at most 256 characters. Each test uses `Regex.IsMatch` with non-backtracking execution and a 100 ms timeout. Invalid or unsupported patterns fail. See the [examples](../../tests/qwen-tasks.json).

The [24-task quality suite](../../tests/qwen-quality.json) adds multi-turn instructions, reasoning, code reading and executable expressions. Each case may specify a `category`. For arithmetic programming tasks use `"integerTests":[[2,3,5],[-1,2,1]]` in place of `expected`. Each triple gives x, y and the expected integer result. The [bounded evaluator](../../src/Switchyard/Benchmarks/IntegerExpression.cs) accepts up to 256 characters and 256 tests, with integer literals, x, y, parentheses, unary minus and the usual `+ - * / %` precedence. It uses checked 32-bit arithmetic and division toward zero. Invalid expressions fail. Neither code checker launches an external process.

```sh
switchyard bench coder.gguf --tasks tests/qwen-quality.json --effort none --temperature 0 \
  --max-tokens 64 --threads 8 --activations q8 --report quality.json
```

The JSON includes a task file hash, results by category and tokens spent on failed attempts. A `repeatedTail` flag means a visible answer ended in at least four repetitions of a period of 1–128 characters spanning at least 48 characters. This heuristic never stops generation or changes scoring. A valid answer can intentionally repeat.

`--report results.json` creates a new file with settings, counters, verdicts and timings in input order. It omits prompts and generated text. Truncated or unfinished answers always fail. Elapsed time covers chat rendering through scoring, including prefill. Divide all attempts' time and generated tokens by total successes. With no successes the ratios are null. The [model comparison](../benchmarks/archive/qwen-quality.md) explains the separate raw sustained decode measurement. Use `--runs N` for raw benchmarks, including [batched draft verification](../research/inference-options.md#multi-token-prediction-and-external-drafts). Task runs reject `--runs` and a positional prompt. With CUDA, `--profile` adds an expert timing summary to the console and report.

See the [workflow format](../benchmarks/workflows.md) to measure multi-turn tasks and tool requests. Direct-only models skip the thinking baseline.

## CPU options

Apply these to local `run`, `serve`, `plan` or `bench`. A remote client uses the host's settings. `plan`, `bench`, interactive `/info` and the load log show the resolved settings.

| Option | Default | Behavior |
| --- | --- | --- |
| `--threads N` | Up to 4 | Limit the workers for matrix products and attention to 1 through the logical processor count visible to .NET. Small workloads use fewer workers. |
| `--kernel auto` | Auto | Select `avx2`, ARM64 `neon` or `scalar` for matrix products. Specify one to force it. Unsupported instructions are rejected before loading. |
| `--expert-map FILE` | Off | Read the [selected MoE layers](mixed-precision.md) from a second pinned GGUF. Even `plan` hashes both files. |
| `--weights packed` | Packed | Retain [supported GGUF matrix encodings](../architecture/k-quants.md) including F16, BF16 and mixed quantizations. `f32` expands them at load time. Existing F32 tensors stay in FP32. |
| `--activations f32` | FP32 | `q8` rounds the input to each packed projection to signed bytes in groups of 32. This can change output and requires a packed projection. |
| `--batch-size N` | 32 | Evaluate 1 to 512 consecutive prompt positions together. Use 1 for serial evaluation. Larger batches increase scratch memory. Damped layer loops and the Qwen3.6 hybrid decoder run serially. |
| `--prompt-cache auto` | Off | Keep up to one context of positions within 1/64 of the runtime memory limit and 512 MiB. |
| `--cache-continuations` | Off | Reuse [completed direct answers](prompt-cache.md#completed-answers) within the explicit prompt cache budget. |
| `--cuda-kv N` | Off | Reserve the first N positions of [compatible FP32 or FP16 attention](cuda.md#device-attention) on the GPU, within the GPU budget. |
| `--cuda-moe-prefill N` | Off | [Stream Q4_K experts](cuda.md#large-moe-prompts) through CUDA for large prompt batches. Use a multiple of 32 from 128 to 8,192. Requires compatible attention, Q8 activations and FP16 device KV. |
| `--cuda-moe-precision q8\|f16` | Q8 | Choose the [projection precision](cuda.md#projection-precision) for large streamed batches. Short batches and decode keep Q8 activations. |
| `--cuda-moe-min N` | Measured | With streamed MoE prefill, skip startup calibration and set the minimum prompt batch size from 32 through the requested maximum. |
| `--cuda-kv-experts` | Off | Use [unused device KV space](cuda.md#borrowing-unused-kv-space) to cache frequently routed experts during prefill. Requires `--cuda-kv` and a batch size of at least 16. Experimental. |
| `--cuda-prefill-mib N` | Off | Reserve N MiB of the GPU budget and N MiB of pinned host memory for [temporary expert uploads](cuda.md#temporary-expert-uploads). Requires a routed model and batch size of at least 16. Can change generated tokens. |
| `--cuda-prefill-adaptive` | Off | [Measure the cost of staging](cuda.md#adaptive-prefill) and reuse slots across paired batches. Requires `--cuda-prefill-mib N`. Can change generated tokens. |
| `--cuda-routing` | Off | [Select experts on device](cuda.md#device-routing) for fully resident layers with static placement. Try `--cuda-placement contiguous`. Can change generated tokens. |
| `--cuda-graphs` | Off | Replay single-token projections, device attention and expert work using [CUDA Graphs](cuda.md#profiling-and-graphs). |
| `--cuda-flash` | Off | Try [Flash-Decoding](cuda.md#device-attention) at 512 or more prior positions. Requires 128-wide heads and `--cuda-kv` above 512. Can change generated tokens. |
| `--prompt-cache N` | See [prompt caching](#prompt-caching) | Maximum total retained positions. `plan` estimates the additional KV storage. |
| `--kv-cache f32` | FP32 | `f16` halves history storage. [`q8`](long-context.md) stores signed bytes and one FP32 scale per group of up to 32 channels. Attention still accumulates in FP32. Either mode can change logits. |
| `--tiled-attention` | Off | [Online softmax](long-context.md#bound-attention-scratch) limits CPU score buffers to 128 positions per query. This can change rounding. Incompatible with `--cuda-kv` and `--tuned`. |

[CUDA](cuda.md) is opt-in on NVIDIA hosts. For local `run`, `serve`, `plan` and `bench`, use `--cuda` for automatic placement, `--cuda-device N` to select a device ordinal or `--cuda-mib N` for a positive budget. Either option enables CUDA. The cap covers resident weights, device KV and temporary expert slots. `plan` previews an explicit weight cap without initializing the device. Load a model to see actual residency. CUDA and Metal cannot be combined. Greedy history lookup supports fixed CUDA placement.

For MoE models, `--cuda-placement` accepts `round-robin` (default), `contiguous`, `frequency`, `balanced`, `adaptive`, `rolling`, [`smoothed`](placement.md#rolling-placement-for-long-responses), [`prefetch`](placement.md#predictive-prefetch) and [`cost`](placement.md#measured-costs). `adaptive` updates placement between requests. `rolling` and `smoothed` move experts during long responses. The latter remembers less frequent selections for longer. `prefetch` predicts near-term demand during decode and reports next-token hits in `bench`, `top` and `status --json`. Use `bench --save-routes FILE` on CPU or CUDA to collect calibration counts for `--cuda-routes FILE`. With an explicit `--cuda-mib` budget, `plan --eval-routes FILE` estimates held-out coverage. See the [placement comparison](placement.md) for a complete experiment.

For a scalar matrix reference run `switchyard bench --kernel scalar --threads 1 --weights f32`. The thread count controls CPU work per request. The HTTP host still admits one generation at a time.

## Benchmark diagnostics

For [mixed-precision experiments](mixed-precision.md), use `bench MODEL --expert-map REF --expert-sweep TEXTS --report OUT`. Add `--compare-maps MAP1,MAP2` to score whole selections against the reference on held-out text. Both modes run on CPU. For [forward selection and export](mixed-precision.md#select-and-pack), use `--select-layers N --output MAP.json` on calibration texts and then `pack MODEL --expert-map MAP.json --output NEW.gguf`.

On a raw benchmark, `--profile` records the time between consecutive samples in groups of 64 steps. The first token comes from prefill. The last window can be shorter. The profile includes wall time in attention projections, attention with KV reads and writes, feed-forward blocks and the final vocabulary projection. Sampling and other work are included in overall throughput. A one-token completion has no decode steps. Each window reports the 95th percentile and maximum token gap. With a prompt cache, `Host KV` reports the shared prefix size and the session's private KV capacity for the last timed request. For greedy completions, `Tokens` compares every measured token ID with the warm-up and reports the first mismatch, including a length difference.

For a greedy raw benchmark, `--profile` prints the SHA-256 of all warm-up output token IDs as consecutive 32-bit integers in machine byte order. Compare hashes across configurations on the same architecture and check whether each measured run matches its own warm-up. Equal decoded text alone can conceal a different token sequence.

For [hybrid MoE](../benchmarks/archive/sustained-moe.md), `Window` includes the GPU share of expert assignments, kernel count per step, expert submission and wait times, total host-to-device traffic, replacement count and time spent updating placement. On CUDA, `Projection` reports host submissions and waits for projection groups, including the vocabulary head. The QKV wait is part of that total. See [timing boundaries](../benchmarks/archive/cuda-decode.md#reading-the-profile). The raw benchmark disables rolling exchanges during warm-up. Use a fresh process for each cold placement trial.

`--metal-output` requires an [optional Apple silicon build](examples.md#experimental-metal-projection) and packed Q8_0 vocabulary weights. It runs that projection on Metal for each sample, with the rest of the model on CPU. Unsupported configurations fail explicitly. Metal output is limited to `bench`.

## Inference controls

Use `plan` and `bench` to try a modified layer schedule. Layer IDs are zero-based. Skipping and repeating layers change the target. Run an unmodified control on the same prompt.

```sh
switchyard plan MODEL --skip-layers 2
switchyard bench MODEL --loop-layers 2-3 --iterations 2
```

### Compare greedy decoding with a draft

Use one optional draft source in a raw benchmark. Each run compares the complete token IDs and finish reason against ordinary greedy decoding on the same target. The benchmark fails on the first disagreement. Compare **elapsed time including prefill** alongside accepted proposals and tokens committed per round. A high acceptance rate alone need not save time.

```sh
switchyard bench MODEL "Repeat this phrase, repeat this phrase, repeat this phrase," --lookup --max-tokens 128
switchyard bench MODEL "Continue this code" --lookup --draft-tokens 3 --cuda --runs 3
switchyard bench MODEL "Continue this code" --adaptive-lookup --runs 3
switchyard run MODEL "Continue this code" --adaptive-lookup --stats
switchyard bench HYBRID_WITH_MTP "Continue this code" --mtp --max-tokens 64 --runs 3
switchyard bench TARGET "Continue this code" --draft-model DRAFT --draft-tokens 2
```

- **`--lookup`** searches the prompt and committed output for repeated suffixes. It proposes up to three following IDs by default. Set `--draft-tokens` from 1 to 7. Use a batch size of at least two. One position in each batch is reserved for a correction or bonus. This works on CPU or fixed CUDA placement with optional `--cuda-kv` and `--cuda-graphs`. Dynamic placement, `--cuda-flash`, `--cuda-routing`, and `--cuda-prefill-mib` are unavailable here.
- **`--adaptive-lookup`** uses the same verifier. It pauses proposals for suffix lengths that have cost more than ordinary decoding, then retries. `--draft-tokens` still caps each proposal. Compare both modes on representative prompts.
- **`--mtp`** loads one trained prediction layer from a `qwen35moe` GGUF. It proposes one token at a time on CPU. The estimate includes prediction weights and KV, with the recurrent checkpoint listed separately. The two trunk steps run in order and share a batched vocabulary projection. Checkpointing and evaluating rejected positions can outweigh any savings.
- **`--draft-model DRAFT`** runs a second model on CPU with matching token IDs, types and end markers. The default is two proposals. Set `--batch-size 1` for serial target verification. External drafts and lookup require nonrecurrent models.

Both lookup modes work in local **raw** `run`. They stream committed text after each round. Use `--stats` for accepted and proposed tokens, skipped matches and rounds. Use `bench` first to check exact agreement with greedy decoding. Ordinary `run` has no side-by-side control. Chat, remote requests and the HTTP service do not use speculation.

These [verification experiments](../research/inference-options.md#multi-token-prediction-and-external-drafts) are off by default. MTP and external draft models require `bench`. Omit sampling options or set only `--temperature 0`. Use an unmodified layer schedule without task files, prompt caching, profiling, monitoring or Metal output.

## Watch a service

Start the host with `serve --monitor`. The view refreshes once a second and exits on Ctrl+C. It shows process CPU and RAM usage, execution settings and prompt cache counters. The CUDA view includes the device, resident weights and budget, placement policy, expert count, kernel launches and the cumulative share of expert assignments on GPU. That share measures routing decisions over the process lifetime. It does not measure GPU busy time. The live view retries lost connections. Device-wide GPU utilization, interactive settings and stale-data warnings are planned.

For a benchmark, use `bench --monitor` with an optional `--port N` (default 8080). This exposes only the status endpoint on loopback for the lifetime of the benchmark. It identifies the current task, run or [mixed-precision calibration](mixed-precision.md) step. A service and a benchmark need separate ports if running concurrently. Draft benchmarks do not support monitoring.

`switchyard top` observes a local service. `switchyard top --remote my-server` shows the same view from another machine. Neither command starts a server or loads a model. Use `switchyard status --remote my-server --json` for a single machine-readable snapshot.

### Status snapshots

`status --json` reads `GET /switchyard/v1/status`. Compare snapshots from the same instance. Process memory includes the runtime, weights and live requests. CUDA statistics distinguish residency from cumulative work. Cache counters are process-local. The monitor never receives prompt or response text.

## Acceptance checks

Run `inspect` and `plan` on the same file. Verify a local greedy response against `run --remote` with a matching prompt, template, limit and execution settings. Connect `top` while generating, cancel the client, and check that the next request succeeds. See the [HTTP checks](http-api.md#acceptance-tests).
