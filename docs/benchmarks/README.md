# Benchmarks

Measure the time to a useful result. A model that generates fewer tokens can finish first even at a lower decode rate. Include failed attempts in time per correct answer and report strict passes separately from formatting errors.

## Reproduce a comparison

1. Select a [pinned fixture](methodology.md#reference-artifacts). Record hardware, runtime version, model hash, execution settings and memory budgets.
2. Check the [numerical reference](correctness.md#independent-numerical-check) where available. Keep both implementations on the same token prefix.
3. Record a raw prompt with `bench MODEL --profile`. Report prompt time, first token, sustained decode and tail latency separately. Distinguish cold loads from cache hits.
4. Run paired [answer checks](correctness.md) and compare the reports with `switchyard compare baseline.json candidate.json`. Use the [workflow suite](workflows.md) for multi-turn and tool behavior.

[Full methodology](methodology.md) · [Fixture inputs](../../tests) · [Experimental controls](../research/inference-options.md)

## Focused measurements

- The [llama.cpp comparison](llama-cpp.md) covers CPU and partial GPU placement on the same C# prompt.
- [Expert precision comparisons](expert-precision.md) track memory, quality, calibration and held-out results across several mixed-precision exports.
- [Cache reuse](cache-reuse.md) measures alternating conversations and prompt-only caching.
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
