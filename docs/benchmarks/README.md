# Benchmarks

Measure the time to a useful result. A model that generates fewer tokens can finish first even at a lower decode rate. Include failed attempts in time per correct answer and report strict passes separately from formatting errors.

For engine optimizations, freeze the weights, prompt and decoding policy. Verify numerical agreement and replay the same workloads before claiming a speedup. A change to the model, precision or prompt needs a separate capability comparison. Keep evaluation cases separate from calibration data.

## Reproduce a comparison

1. Select a [pinned fixture](methodology.md#reference-artifacts). Record hardware, runtime version, model hash, execution settings and memory budgets.
2. Check the [numerical reference](correctness.md#independent-numerical-check) where available. Keep both implementations on the same token prefix.
3. Record a raw prompt with `bench MODEL --profile`. Report prompt time, first token, sustained decode and tail latency separately. Distinguish cold loads from cache hits.
4. Run paired [answer checks](correctness.md) and compare the reports with `switchyard compare baseline.json candidate.json`. Use the [workflow suite](workflows.md) for multi-turn and tool behavior.

[Full methodology](methodology.md) · [Fixture inputs](../../tests) · [Experimental controls](../research/inference-options.md)

## Focused measurements

- [Testing changes to inference precision](fidelity.md) covers full-vocabulary comparisons at increasing depth and 500 graded cases with held-out task families.
- [Matched 32K sessions](matched-session.md) compare five replays per engine with the same GPU layers, KV window and prefill limit. The [repository review and live Pi edit](repository-session.md) cover tuning and a verified change.
- [Long-context generation](longform.md) compares a poker CLI and a five-minute presentation with 4K, 8K and 16K input packets. The [Coder 30B pilot](coder-longform.md) measures CUDA kernel changes and CPU batch sizes with matched answers. It also compares two model exports.
- The [llama.cpp decode comparison](llama-cpp.md) uses one external clock and checks the completion text for fixed and dynamic GPU expert placement and CPU-only runs.
- [Expert precision comparisons](expert-precision.md) track memory, quality, calibration and held-out results across several mixed-precision exports.
- [Cache reuse](cache-reuse.md) measures alternating conversations and prompt-only caching.
- [Expert residency, speculative lookup and CUDA prefill](residency-and-lookup.md) separates fixed-route replay, matching completions and kernel timing.
- [Long-prompt CPU performance](packed-projections.md) separates prompt and generation gains for Q4_K_M and Q6_K.
- [CPU memory bandwidth](cpu-bandwidth.md) measures packed expert projections, Arm64 decode and host read-ahead during CUDA attention.
- [Mixed CPU and GPU execution](mixed-execution.md) measures return traffic during prefill and [asynchronous expert uploads](mixed-execution.md#background-expert-uploads) during decode.
- [CUDA graphs for sustained decode](cuda-graphs.md) measures attention replay and CPU expert overlap on a short prompt and two 4K requests.
- [CUDA experts and verification](cuda-experts.md) compares fixed and adaptive uploads, device routing, graph replay and greedy history lookup.
- [CUDA attention](cuda-attention.md) compares grouped prefill and Flash-Decoding with FP32 and FP16 history, including model-level checks.
- [Early Windows CUDA measurements](cuda-windows.md) record the original partial-residency baseline.

## Historical measurements

These reports preserve the builds, machines, peer versions and inputs used for individual experiments. Performance numbers from different rows may use different models or timing boundaries.

| Topic | Reports |
| --- | --- |
| Expert residency | [CPU and CUDA splits](archive/moe-performance.md), [sustained MoE](archive/sustained-moe.md), [projection synchronization](archive/cuda-decode.md) |
| Dense CPU | [Initial baseline](archive/qwen3-cpu.md), [packed weights](archive/cpu-comparison.md), [worker reuse](archive/decode-comparison.md) |
| Attention and history | [Paired attention](archive/attention.md), [prompt reuse](archive/prefill.md), [FP16 history](archive/sustained-decode.md) |
| Apple silicon | [CPU and Metal](archive/apple-silicon.md) |
| Answer quality | [Output budgets](archive/qwen-peer.md), [model and draft comparisons](archive/qwen-quality.md) |

Raw measurements are kept [beside the original reports](archive).
