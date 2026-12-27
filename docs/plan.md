# Switchyard implementation plan

The [design](design.md) targets a headless HTTP service and a Pi tool loop with a model larger than VRAM. The five stages below are proposed. The first two run on the MacBook. The first full MoE run uses the desktop.

**Verified starting point.** On Apple Silicon, the Release CLI at `c387edf` matched llama.cpp `a730967` on 24-token greedy TinyStories continuations for `Once upon a time`, `One day, Lily`, and `The little dog`. This check compares text. The numerical checks below will cover intermediate values as well.

## 1. Stream TinyStories through the service

**First change.** Capture the current [smoke run](../README.md#apple-silicon-smoke-run) as a regression check. Extract a request-scoped session from `LlamaModel.Generate` with prompt ingestion, a single decode step, and cancellation. Keep the CLI syntax and completion text. Expose generated token IDs to tests and decode text incrementally.

**Second change.** Add a `serve` mode using ASP.NET Core. Load one model at startup, give it a stable ID, and route JSON and streaming requests through the same session path. A script should start the host, wait for readiness, and submit this proposed request with `stream` both false and true.

```json
{
  "model": "stories15m",
  "messages": [{ "role": "user", "content": "Once upon a time" }],
  "max_completion_tokens": 24,
  "stream": true
}
```

**Acceptance checks**

- CLI output, JSON content, and concatenated stream text match the README completion. A test observes the first nonempty content delta while later generation is still pending. Split UTF-8 byte sequences decode correctly.
- EOS, output limit, context overflow, malformed requests, and a busy server produce the expected terminal events or errors. A truncated model fails before readiness.
- After cancellation during either prefill or decode, the next request succeeds with clean state and the same result. Repeated requests reuse the loaded weights.

## 2. Serve real chat on the MacBook

Implement the [Qwen3 dimensions and tokenizer](design.md#model-support) on CPU. Use the 0.6B model's template with `enable_thinking=false` for the initial chat tests. Compare against the reference with the same rendered prompt. Keep greedy mode for regression tests. [Qwen3 chat modes](https://huggingface.co/Qwen/Qwen3-0.6B)

**Pass when** a two-turn conversation with system, user, and assistant history produces the expected prompt bytes and token IDs, including Unicode, whitespace, and special-token boundaries. The test script receives usage and finish reasons in both response modes. Pi with `--no-tools` can stream a complete response from the configured provider. [Pi command line](https://docs.earendil.com/pi/latest/cli)

## 3. Prove sparse execution on CPU

Two independent checks keep the desktop model out of the Mac iteration loop.

- **Packed weights.** Extend [GGUF loading](../src/Switchyard/Gguf.cs) to expose typed tensor slices. Compare `Q8_0` and `Q4_K` matrix products against a scalar unpack-and-multiply reference using known blocks, nonzero offsets, and multiple rows. Cover malformed shapes and truncated data. Run Qwen3-0.6B with packed weights.
- **Routing.** Use a tiny deterministic MoE fixture with hand-checkable scores and expert outputs. Cover expert ordering, ties, normalized weights, repeated selections across prompt tokens, and a forced split between two CPU partitions. Compare serial, grouped prefill, and split results. Include a case with a non-contiguous set of expert IDs.

Then run the pinned Coder GGUF on a host with enough RAM for its packed weights and runtime state. Check its tensor inventory against the [memory estimate](design.md#worked-example). Capture a CPU baseline and [replay routing traces](moe-survey.md#first-measurements) under several memory budgets. The external llama.cpp baseline can run as soon as the artifact is available.

**Pass when** the desktop model produces reference-checked logits and expert selections for fixed prefixes without expanding the model to FP32. The Mac tests isolate routing and packing failures independently.

## 4. Add CUDA on Windows and Linux

Run dense Qwen3-0.6B on CUDA first to isolate transfer, attention, KV, and packed matrix errors. Exercise model load, cancellation, shutdown, and resource release on both operating systems. Keep the CPU build usable on machines without CUDA.

Add Coder expert kernels and run a contiguous layer split, then a fixed per-expert split. Log the estimated and observed allocation per device. Check that the requested split actually executes work on both devices.

**Pass when** both operating systems run the same CUDA path and pass the numerical checks. On the reference Windows desktop, serve Coder within measured available VRAM and record both placements under the same cap. Capture a trace of a mixed layer showing CPU work, GPU work, transfers, and synchronization.

## 5. Complete a Pi task and choose a placement

Test the Coder template and tool parser with recorded fragments independently of GPU availability. Include a split tag, multiline arguments, malformed output, and a tool result associated with the wrong call ID.

**End-to-end check.** Give Pi a single read tool and a temporary file containing a fresh value absent from the prompt. Ask for the value through the desktop service. Verify that Pi receives a structured call, reads the file, returns the matching tool result, and streams the correct answer. Record time to first content on the follow-up turn as well as total task time.

**Decision.** Use the [benchmark protocol](#benchmark-protocol) to compare working configurations. If repeated prompt processing dominates tool turns, test prefix reuse. If CPU expert reads dominate, test more GPU residency. If the mixed split spends most of its time waiting, reduce crossings. Keep the simpler policy when differences fall inside run-to-run variation.

## Reference artifacts

Use these published SHA-256 values to identify the exact GGUF files. Keep weights in the ignored `models/` directory. Record the file digest and reference build with every set of expected outputs.

| Fixture | SHA-256 |
| --- | --- |
| [TinyStories 15M Q8_0](https://huggingface.co/ggml-org/tiny-llamas/blob/main/stories15M-q8_0.gguf) | `2eda49203f2f044f3dddf29a7dd7cc861ef5a0340f518a19613d73ba6d9c06b6` |
| [Qwen3-0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/blob/main/Qwen3-0.6B-Q8_0.gguf) | `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031` |
| [Qwen3-Coder-30B-A3B-Instruct Q4_K_M](https://huggingface.co/ggml-org/Qwen3-Coder-30B-A3B-Instruct-GGUF/blob/main/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf) | `f6050b4da22869aa3fb9d94bb3314e9fc5a027d4741c1f97761c387d6b2b2335` |

[Qwen3-Coder-Next Q4_K_M](https://huggingface.co/Qwen/Qwen3-Coder-Next-GGUF) is a later 48 GB stress test. It requires a separate model implementation.

## Numerical checks

Compare implementations at identical token prefixes. Feed the same next token into both runs after each comparison so one sampling difference cannot shift the rest of the trace.

1. Check prompt bytes, token IDs, positions, shapes, and stop IDs exactly. Compare cached decode with a fresh evaluation of the same prefix.
2. Check packed kernels, attention output, router scores, selected expert IDs and weights, and final logits. Record maximum absolute error and relative error away from zero. Define per-operation tolerances from the scalar reference and precision before accepting an optimized path. Reject non-finite results.
3. For a different expert or greedy token, inspect the score gap at the selection boundary and find the first divergent layer. Require exact selections on unambiguous fixtures. Investigate near ties separately.

## Benchmark protocol

Use one active sequence, the same GGUF, matching prompt token IDs, and the same context and VRAM budget. Compare CPU-only, both static splits, and a tuned [llama.cpp hybrid run](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md). Add adaptive placement only after measuring reuse on a separate calibration workload.

- **Workloads.** For Coder, start with 128 and 4,096 input tokens, an 8,192-position context, and up to 128 new tokens. Use a fixed continuation for kernel comparisons and normal generation for the Pi task. Time the initial prompt, decode, and short tool return separately. Report actual token counts, reused prefix length, newly processed tokens, and any early EOS.
- **Portability.** Report the fraction of expert bytes that fits after reserving other allocations. Sweep that fraction on the development machine. Repeat on other hosts with their own CPU, GPU, and simultaneous transfer measurements before recommending a default.
- **Runs.** Record CPU, RAM configuration, GPU, OS, driver, builds, thread count, cache precision, placement, and memory cap. Measure fresh process start to ready separately from first request. Report filesystem cache state when known. After warm-up, repeat each workload at least five times and retain individual results.
- **Latency.** Measure request to first nonempty content at the client. Record server prefill time, first-token time, and subsequent token timestamps. Compute decode tokens/s as `(tokens − 1) / seconds from first to last token` for at least two tokens. Report median and p95 inter-token gaps. A stream chunk can contain several tokens.
- **Resources.** Report peak resident RAM, peak VRAM, transfer bytes by direction, and CPU/GPU execution and wait times. Use wall time for the end-to-end result because CPU and GPU work may overlap.

Set throughput and latency targets after reviewing these measurements on the reference hardware.
