# Switchyard implementation plan

The first release targets the [HTTP contract](http-api.md), including function calls on capable models. The CPU host supports streaming, prompt reuse, hybrid-template Qwen3 tools and [Qwen3MoE](moe.md). The [experimental CUDA path](cuda.md) supports fixed, adaptive, rolling and [predictive expert placement](placement.md#predictive-prefetch) during [sustained decode](sustained-moe.md). Remaining release checks include Linux GPU validation, longer-context quality and Coder's XML tool format.

**Verified starting point.** On Apple Silicon, the Release CLI at `c387edf` matched llama.cpp `a730967` on 24-token greedy TinyStories continuations for `Once upon a time`, `One day, Lily`, and `The little dog`. This check compares text. The numerical checks below will cover intermediate values as well.

## CLI and monitoring

Develop the [CLI](cli.md) alongside the runtime. Keep the HTTP release checks independent of the terminal UI.

- **Stage 1.** Add local `list`, `inspect`, and `run` around the shared generation session. Once `serve` is available, test `run --remote` with the same prompt. Collect phase, token, CPU, and memory counters on the host.
- **Stage 2.** Local and remote `run --chat` retain interactive history until `/clear`. The read-only CPU snapshot, `status --json` and `top --remote my-server` landed alongside stage 1. Extend the [CLI acceptance checks](cli.md#acceptance-checks) to reconnection and service restarts.
- **Stages 3–5.** Extend snapshots with observed expert selections, device budgets, residency, and transfer counters as each backend exposes them. Compare the effective settings with the planner's estimates.

## 1. Stream TinyStories through the service

**Implemented.** The [session](../src/Switchyard/GenerationSession.cs) supports prompt ingestion, a single decode step, token IDs, incremental text, and cancellation. [Regression tests](../tests/Switchyard.Tests/SmokeTests.cs) capture three greedy continuations from the original runner.

The [ASP.NET Core host](../src/Switchyard/Service.cs) loads one model at startup and routes JSON and streaming requests through the same session path. The [smoke test](../tests/smoke.py) starts the host, checks the model ID in `GET /v1/models`, and exercises `POST /v1/chat/completions`. The fixture passes through one user message as a raw prompt.

```json
{
  "model": "stories15m",
  "messages": [{ "role": "user", "content": "Once upon a time" }],
  "temperature": 0,
  "max_completion_tokens": 24,
  "stream": true
}
```

**Acceptance checks**

- CLI output, JSON content, and concatenated stream text match the README completion. A test observes the first nonempty content delta while later generation is still pending. Split UTF-8 byte sequences decode correctly.
- EOS, output limit, context overflow, malformed requests, and a busy server produce the expected terminal events or errors. A truncated model fails before readiness.
- After cancellation during either prefill or decode, the next request succeeds with clean state and the same result. Repeated requests reuse the loaded weights.

## 2. Release general chat and model-dependent functions

**Implemented for benchmarking.** The [Qwen3 dimensions and tokenizer](design.md#model-support) run on CPU. [Reference tests](../tests/Switchyard.Tests/QwenTests.cs) cover byte-level BPE, Unicode, whitespace, special tokens, greedy generation, and selected raw logits.

**Text chat implemented.** The [Qwen3 adapter](cli.md#qwen3-chat) renders conversation history and supports both thinking modes. Qwen3-0.6B tests compare seeded local, JSON and streaming responses and exercise hidden stops. The [four-model benchmark](qwen-quality.md) measures successful tasks per minute, tokens per success and first visible text. Expand the task set and repeat across seeds before using these results to select defaults. [Qwen3 chat modes](https://huggingface.co/Qwen/Qwen3-0.6B)

**Functions.** Switchable Qwen3 now handles definitions, calls and client-supplied results over JSON and SSE. [Tests](../tests/Switchyard.Tests/FunctionTests.cs) exercise the adapter, and [workflow benchmarks](workflows.md) include the time to check calls and provide fixture results. Add a separate Coder XML adapter with its own reference cases before advertising Coder tools.

**Release checks.** Run the [acceptance tests](http-api.md#acceptance-tests) against the service. Verify discovery, two-turn chat, streaming and JSON, usage, validation, disconnects, and recovery. Exercise a client-owned lookup with a fresh result, plus an unsupported-tools request on a text-only model. Run Pi as an additional client alongside a script and the OpenAI SDK. Record which model, adapter, and client versions passed.

## 3. Prove sparse execution on CPU

The [packed loader](k-quants.md) supports Q8_0, Q3_K, Q4_K, Q5_K and Q6_K with malformed file and numerical checks. [Grouped Qwen3MoE execution](moe.md) has a generated GGUF, an independent first-layer numerical check and a test of mixed CPU/GPU expert placement. Extend routing and logit comparisons across the full schedule and [replay routing traces](moe-survey.md#first-measurements) under several budgets.

**Pass when** the packed MoE model produces reference-checked logits and expert selections for fixed prefixes without expanding the model to FP32. Run the API checks again with its own chat and tool format.

## 4. Add CUDA on Windows and Linux

The [CUDA backend](cuda.md) can keep groups of projections and whole experts on one GPU. It submits device work before computing CPU experts and waits before the weighted sum. Windows checks cover dense Qwen3, the mixed MoE fixture and all 48 layers of [Coder with partial GPU residency](cuda.md#full-model-on-windows). The [Windows benchmarks](moe-performance.md) include contiguous placement, held-out routing counts, a CUDA peer and mixed-layer timing. Test Linux with an actual NVIDIA driver and collect a hardware timeline to separate kernel execution from transfer time.

**Pass when** both operating systems run the same CUDA path and pass the numerical and API checks. Exercise partial residency with a model that exceeds usable device memory or with an explicit memory cap. Compare both placements under the same cap. Capture a trace of a mixed layer showing CPU work, GPU work, transfers, and synchronization.

## 5. Tune placement against interactive workloads

Run initial prompts, decode, and short follow-up prompts on held-out tasks. Include an agent tool return with a long shared prefix. Check the answer and measure the follow-up latency and total task time. Compare with the same message history replayed directly over HTTP to separate client and tool time from inference.

**Speed and correctness.** [Paired benchmarks](correctness.md) check task-level regressions, verified formatting errors, and time per strict pass. Test optional device attention against the same model, task hash and total GPU cap. Keep the independent token, top-logit and routing check alongside the task tests. Extend it to longer prefixes and a reasoning-capable MoE before changing defaults.

**Measured workloads.** [CUDA decode measurements](cuda-decode.md) separate projection waits from expert work and compare the same C# completion with llama.cpp. [Coder measurements](moe-performance.md) cover five expert placement policies and compare time per correct answer with the previous engine. Compare the [multi-turn and tool fixtures](workflows.md) with [prompt caching](prompt-cache.md) enabled and disabled. Track hits, actual KV use, evictions and time per correct workflow.

**Decision.** Use the [benchmark protocol](#benchmark-protocol) to compare working configurations. If repeated prompt processing dominates tool turns, test prefix reuse. If CPU expert reads dominate, test more GPU residency. If the mixed split spends most of its time waiting, reduce crossings. Keep the simpler policy when differences fall inside run-to-run variation.

## Optional inference experiments

Keep the [inference controls](inference-options.md) outside the first HTTP release criteria. Introduce them in `plan` and `bench` first. Keep the default execution path as a reproducible control for each artifact and backend.

**Mixed precision.** The [expert precision experiment](mixed-precision.md) supports pinned layer maps, CPU sensitivity sweeps, forward selection, single-file GGUF export and comparisons against held-out prefixes. Check quality and elapsed time on larger workloads before tuning CUDA residency for a new map.

**Multi-token verification.** The [external draft benchmark](inference-options.md#multi-token-prediction-and-external-drafts) checks greedy proposals in causal batches and compares all emitted IDs with ordinary target decoding. Use `--batch-size 1` for the serial control. The [Qwen regression test](../tests/Switchyard.Tests/QwenTests.cs) forces a rejection and compares subsequent tokens and final logits with the baseline. Reuse that verifier for a checkpoint with trained multi-token prediction heads once its architecture, tensors and token offsets have reference tests.

1. **After the CPU reference works**, check that an unchanged block schedule reproduces the original token IDs. Use a small dense model for skip and loop mechanics. Compare looped cache contents and logits at each prefix across serial, chunked, and fresh evaluation. Verify that a repeated block shares weights and retains one KV entry per position. Check allocated bytes against the plan.
2. **After stage 3**, sweep one change at a time on the same held-out tasks. For Coder, start with eight, seven, and six experts. Separately test a single skipped block and one repeated range. Check router ranking and renormalization against a scalar reference. Score any collapsed GGUF as a separate artifact.
3. **Once expert routing works**, test greedy self-speculation with two proposed tokens, then vary the length. On the same backend require identical emitted token IDs to ordinary greedy decode. Force first and middle mismatches, full acceptance, EOS, length limits, cross-round stops, and cancellation. Check the next logits after rollback. Reject a draft containing a complete tool call and verify that its bytes and usage never escape.
4. **After stage 4**, compare unrestricted and GPU-resident drafting at the same draft length, expert count, context, and memory cap. Record proposed, accepted, and committed counts, verification time, repair time, distinct expert bytes touched, CPU work, and link traffic. Test both high and low expert reuse. Include the second KV cache in peak memory.
5. **Before sampled speculation**, verify the acceptance and correction probabilities on small distributions with shared and disjoint support. Check empirical token frequencies against the target under temperature and top-p. Exercise ordinary decode fallback and report it in [status](cli.md#watch-a-service).

**Decision for unchanged targets.** Follow the [benchmark protocol](#benchmark-protocol). Compare end-to-end latency, first token, p95 token gaps, committed tokens per second, and peak memory. Recommend drafting only where repeatable gains cover setup and verification costs. Include disabling speculation as a candidate.

**Decision for altered targets.** Choose task thresholds before measuring. Freeze the plan after calibration. Report changes from the original model in held-out text loss, coding test pass rate, valid tool calls, argument accuracy, and completed tool loops alongside latency and memory. Recheck each advertised [API capability](http-api.md#acceptance-tests). Publish the tradeoff under a separate model ID. Keep a faster but lower-scoring variant out of automatic tuning for the original target.

## Execution checks

Choose the check by the [execution profile](design.md#execution-profiles). The GGUFs below provide reproducible comparisons. Additional models can exercise the same checks.

| Available capability | Test |
| --- | --- |
| CPU only | Build without GPU libraries, run the small fixtures and service tests, and compare token and numerical results. |
| GPU with full residency | Use a fitting model to validate a complete device path, including sampling, cancellation, and cleanup. |
| GPU with partial residency | Force two or more feasible budgets, confirm placement and memory peaks, and compare with the CPU reference at identical prefixes. |
| Shared physical memory, when supported | Verify peak physical memory and contention under simultaneous CPU/GPU work. |

The Apple Silicon MacBook is one example for CPU iteration. The Ryzen desktop with 128 GB DDR5 and a 10 GB RTX 3080 is one example for CUDA tests. Record each machine's actual configuration with its results. Keep expected results and acceptance criteria independent of machine identity.

## Reference artifacts

Use these published SHA-256 values to identify the exact GGUF files. Keep weights in the ignored `models/` directory. Record the file digest and reference build with every set of expected outputs.

| Fixture | SHA-256 |
| --- | --- |
| [TinyStories 15M Q8_0](https://huggingface.co/ggml-org/tiny-llamas/blob/main/stories15M-q8_0.gguf) | `2eda49203f2f044f3dddf29a7dd7cc861ef5a0340f518a19613d73ba6d9c06b6` |
| [Qwen3-0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/blob/main/Qwen3-0.6B-Q8_0.gguf) | `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031` |
| [Qwen3-Coder-30B-A3B-Instruct Q3_K_S](https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/blob/b17cb02dd882d5b6ab62fc777ad2995f19668350/Qwen3-Coder-30B-A3B-Instruct-Q3_K_S.gguf) | `17d51f5310e9a598e5ac914d30f401fb2d1bc3b6a06a846919099eac09364ae1` |
| [Qwen3-Coder-30B-A3B-Instruct Q4_K_M](https://huggingface.co/ggml-org/Qwen3-Coder-30B-A3B-Instruct-GGUF/blob/main/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf) | `f6050b4da22869aa3fb9d94bb3314e9fc5a027d4741c1f97761c387d6b2b2335` |

[Qwen3-Coder-Next Q4_K_M](https://huggingface.co/Qwen/Qwen3-Coder-Next-GGUF) is a later 48 GB stress test. It requires a separate model implementation.

## Numerical checks

Compare implementations at identical token prefixes. Feed the same next token into both runs after each comparison so one sampling difference cannot shift the rest of the trace.

1. Check prompt bytes, token IDs, positions, shapes, and stop IDs exactly. Compare cached decode with a fresh evaluation of the same prefix.
2. Check packed kernels, attention output, router scores, selected expert IDs and weights, and final logits. Record maximum absolute error and relative error away from zero. Define per-operation tolerances from the scalar reference and precision before accepting an optimized path. Reject non-finite results.
3. For a different expert or greedy token, inspect the score gap at the selection boundary and find the first divergent layer. Require exact selections on unambiguous fixtures. Investigate near ties separately.

## Benchmark protocol

**Compare time to a correct result.** For an application workload, agree on success criteria and a minimum acceptable pass rate before selecting the fastest configuration. Hold tasks, scoring and retry policy fixed. Report successes, failures, truncations, time to first visible answer, total elapsed time, prompt tokens, thinking tokens and all generated tokens. Divide total time and generated tokens for all attempts by the number of successes. Report these ratios as unavailable when nothing passes. Include failed calls, retries and tool round trips in agent workloads. Use [`bench --tasks`](attention.md#time-and-tokens-per-correct-answer) for the initial exact-answer checks. For coding agents, extend this to held-out tasks validated by tests.

For the [dense CPU comparison](decode-comparison.md), use the pinned Qwen3-0.6B Q8_0 file. Keep TinyStories for fast CLI and service regressions. [`bench`](../README.md#benchmark-qwen3-06b) times a single prompt with one warm-up and five measured runs. The [prefill comparison](prefill.md) separates fresh, repeated and changed prompts. Report the actual number of reused tokens. Disable caching for fresh-prompt comparisons. The [sustained decode comparison](sustained-decode.md) tracks attention cost over 512 steps with both KV precisions and the optional Metal output projection. The [original layer experiments](qwen3-cpu.md) used the older expanded FP32 runner. The longer workloads below target the later MoE implementation.

Use one active sequence, the same GGUF, matching prompt token IDs, and the same context and VRAM budget. Compare CPU-only, both static splits, and a tuned [llama.cpp hybrid run](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md). Add adaptive placement only after measuring reuse on a separate calibration workload.

- **Workloads.** For Coder, start with 128 and 4,096 input tokens, an 8,192-position context, and up to 128 new tokens. Use a fixed continuation for kernel comparisons and normal generation for the interactive task. Time the initial prompt, decode, and short tool return separately. Report actual token counts, reused prefix length, newly processed tokens, and any early EOS.
- **Portability.** Report the fraction of expert bytes that fits after reserving other allocations. Sweep that fraction on each test host. Repeat on other hosts with their own CPU, GPU, and simultaneous transfer measurements before recommending a default.
- **Runs.** Record CPU, RAM configuration, GPU, OS, driver, builds, thread count, cache precision, placement, and memory cap. Measure fresh process start to ready separately from first request. Report filesystem cache state when known. After warm-up, repeat each workload at least five times and retain individual results.
- **Latency.** Measure request to first nonempty content at the client. Record server prefill time, first-token time, and subsequent token timestamps. Compute decode tokens/s as `(tokens − 1) / seconds from first to last token` for at least two tokens. Report median and p95 inter-token gaps. A stream chunk can contain several tokens.
- **Resources.** Report peak resident RAM, peak VRAM, transfer bytes by direction, and CPU/GPU execution and wait times. Use wall time for the end-to-end result because CPU and GPU work may overlap.

Set throughput and latency targets after reviewing these measurements across the available execution profiles.
