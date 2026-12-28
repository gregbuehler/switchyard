# Benchmark protocol and fixtures

## Execution checks

Choose the check by the [execution profile](../architecture/runtime.md#execution-profiles). The GGUFs below provide reproducible comparisons. Additional models can exercise the same checks.

| Available capability | Test |
| --- | --- |
| CPU only | Build without GPU libraries, run the small fixtures and service tests, and compare token and numerical results. |
| GPU with full residency | Use a fitting model to validate a complete device path, including sampling, cancellation, and cleanup. |
| GPU with partial residency | Force two or more feasible budgets, confirm placement and memory peaks, and compare with the CPU reference at identical prefixes. |
| Shared physical memory, when supported | Verify peak physical memory and contention under simultaneous CPU/GPU work. |

Record each machine's actual configuration with its results. Keep expected results and acceptance criteria independent of machine identity.

## Reference artifacts

Use these published SHA-256 values to identify the exact GGUF files. Keep weights in the ignored `models/` directory. Record the file digest and reference build with every set of expected outputs.

| Fixture | SHA-256 |
| --- | --- |
| [TinyStories 15M Q8_0](https://huggingface.co/ggml-org/tiny-llamas/blob/main/stories15M-q8_0.gguf) | `2eda49203f2f044f3dddf29a7dd7cc861ef5a0340f518a19613d73ba6d9c06b6` |
| [Qwen3-0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/blob/main/Qwen3-0.6B-Q8_0.gguf) | `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031` |
| [Granite 3.1 1B-A400M Instruct Q4_K_M](https://huggingface.co/bartowski/granite-3.1-1b-a400m-instruct-GGUF/blob/940d2e1f9f65330615c7c8e980e6c5ac73d3360c/granite-3.1-1b-a400m-instruct-Q4_K_M.gguf) | `3a2ec1c2a78cb29d901e29bbf5162dcd03381e13803d2cbdcff838d4d08142eb` |
| [Qwen3-Coder-30B-A3B-Instruct Q3_K_S](https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/blob/b17cb02dd882d5b6ab62fc777ad2995f19668350/Qwen3-Coder-30B-A3B-Instruct-Q3_K_S.gguf) | `17d51f5310e9a598e5ac914d30f401fb2d1bc3b6a06a846919099eac09364ae1` |
| [Qwen3-Coder-30B-A3B-Instruct Q4_K_M](https://huggingface.co/ggml-org/Qwen3-Coder-30B-A3B-Instruct-GGUF/blob/main/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf) | `f6050b4da22869aa3fb9d94bb3314e9fc5a027d4741c1f97761c387d6b2b2335` |

[Qwen3-Coder-Next Q4_K_M](https://huggingface.co/Qwen/Qwen3-Coder-Next-GGUF) is a later 48 GB stress test. It requires a separate model implementation.

## Numerical checks

Compare implementations at identical token prefixes. Feed the same next token into both runs after each comparison so one sampling difference cannot shift the rest of the trace.

1. Check prompt bytes, token IDs, positions, shapes, and stop IDs exactly. Compare cached decode with a fresh evaluation of the same prefix.
2. Check packed kernels, attention output, router scores, selected expert IDs and weights, and final logits. Record maximum absolute error and relative error away from zero. Define per-operation tolerances from the scalar reference and precision before accepting an optimized path. Reject non-finite results.
3. For a different expert or greedy token, inspect the score gap at the selection boundary and find the first divergent layer. Require exact selections on unambiguous fixtures. Investigate near ties separately.

## Benchmark protocol

**Compare time to a correct result.** For an application workload, agree on success criteria and a minimum acceptable pass rate before selecting the fastest configuration. Hold tasks, scoring and retry policy fixed. Report successes, failures, truncations, time to first visible answer, total elapsed time, prompt tokens, thinking tokens and all generated tokens. Divide total time and generated tokens for all attempts by the number of successes. Report these ratios as unavailable when nothing passes. Include failed calls, retries and tool round trips in agent workloads. Use [`bench --tasks`](archive/attention.md#time-and-tokens-per-correct-answer) for the initial exact-answer checks. For coding agents, extend this to held-out tasks validated by tests.

For the [dense CPU comparison](archive/decode-comparison.md), use the pinned Qwen3-0.6B Q8_0 file. Keep TinyStories for fast CLI and service regressions. [`bench`](../guides/examples.md#benchmark-qwen3-06b) times a single prompt with one warm-up and five measured runs. The [prefill comparison](archive/prefill.md) separates fresh, repeated and changed prompts. Report the actual number of reused tokens. Disable caching for fresh-prompt comparisons. The [sustained decode comparison](archive/sustained-decode.md) tracks attention cost over 512 steps with both KV precisions and the optional Metal output projection. The [original layer experiments](archive/qwen3-cpu.md) used the older expanded FP32 runner. The longer workloads below target the later MoE implementation.

Use one active sequence, the same GGUF, matching prompt token IDs, and the same context and VRAM budget. Compare CPU-only, both static splits, and a tuned [llama.cpp hybrid run](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md). Add adaptive placement only after measuring reuse on a separate calibration workload.

- **Workloads.** For Coder, start with 128 and 4,096 input tokens, an 8,192-position context, and up to 128 new tokens. Use a fixed continuation for kernel comparisons and normal generation for the interactive task. Time the initial prompt, decode, and short tool return separately. Report actual token counts, reused prefix length, newly processed tokens, and any early EOS.
- **Portability.** Report the fraction of expert bytes that fits after reserving other allocations. Sweep that fraction on each test host. Repeat on other hosts with their own CPU, GPU, and simultaneous transfer measurements before recommending a default.
- **Runs.** Record CPU, RAM configuration, GPU, OS, driver, builds, thread count, cache precision, placement, and memory cap. Measure fresh process start to ready separately from first request. Report filesystem cache state when known. After warm-up, repeat each workload at least five times and retain individual results.
- **Latency.** Measure request to first nonempty content at the client. Record server prefill time, first-token time, and subsequent token timestamps. Compute decode tokens/s as `(tokens − 1) / seconds from first to last token` for at least two tokens. Report median and p95 inter-token gaps. A stream chunk can contain several tokens.
- **Resources.** Report peak resident RAM, peak VRAM, transfer bytes by direction, and CPU/GPU execution and wait times. Use wall time for the end-to-end result because CPU and GPU work may overlap.

Set throughput and latency targets after reviewing these measurements across the available execution profiles.
