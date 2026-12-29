# Serving MoE models beyond GPU memory

Research snapshot · 26 December 2026 · [Runtime design](../architecture/runtime.md) · [Implementation plan](../roadmap.md)

**First experiment for Switchyard.** Keep a fixed pool of frequently used experts on the GPU across requests. Run the remaining selected experts on the CPU during decode and short tool returns. For a long prompt, test whether enough tokens use each missing expert to justify uploading its weights once. Measure the crossover for each machine, tensor format, and model.

This is a survey of documented implementations and published results. Since this survey, Switchyard has [benchmarked five placement policies](../benchmarks/archive/moe-performance.md) with the full Coder model. The focus is interactive inference with the original router decisions and packed weights.

## Engines worth comparing

| Engine | How it handles limited memory | What to borrow or measure |
| --- | --- | --- |
| [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md) | Host experts, optional GPU cache, configurable CPU share of cache misses, and a direct I/O path. Small and large batches take different paths. | Primary GGUF baseline. Compare CPU experts alone, cache plus uploads, and cache plus CPU execution. Record the build, load mode, and cache flags. |
| [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp/blob/main/docs/parameters.md) | CPU expert placement, cache policies, packed kernels, fused gate/up work, and deferred expert page loading on Linux. | Second GGUF baseline. Measure process launch through first answer to catch startup work shifted into page faults. Keep the model's original expert count. |
| [KTransformers with SGLang](https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/kt-kernel/experts-sched-Tutorial.md) | An expert mask assigns individual experts to devices. Placement can use measured frequency or an even allocation across layers. | Compare global frequency with equal per-layer quotas. Select CPU kernels by supported instruction set. [KT-Kernel](https://github.com/kvcache-ai/ktransformers/blob/main/kt-kernel/README.md) |
| [FreeToken](https://github.com/FlashML-org/FreeToken/blob/main/docs/performance/decode.md) | Splits misses between CPU execution and GPU uploads using measured throughput. | Measure CPU expert work and host-to-device copies **concurrently**. They compete for host memory bandwidth. |
| [MoE-Infinity](https://github.com/EfficientMoE/MoE-Infinity) | Uses activation traces to cache and prefetch experts from host memory or SSD. | Record routes before investing in prediction. Replay traces to reject policies with high traffic or little reuse. |
| [vLLM](https://docs.vllm.ai/en/latest/configuration/engine_args/) | Can target expert parameters for GPU access to host memory or asynchronously prefetch groups of layers. | Compare GPU reads over the interconnect with explicit copies and CPU computation. Account for repeated reads. |
| [Strata](https://github.com/Niko1221/Strata) | Places experts across VRAM, RAM, and SSD on several GPU families, with model-specific formats. | See the [benchmark comparisons and proposed experiments](unsloth-and-strata.md#where-strata-gains-time). |
| [vLLM Metal](https://docs.vllm.ai/projects/vllm-metal/en/latest/moe_offload/) | Caches disk-backed experts in unified memory and remaps selected IDs for execution. | Budget the temporary working set during prefill. A layer can touch more experts than the cache retains. |

Only compare speeds directly when the model artifact, precision, routing, prompt, context, and resource limits match. Use engines requiring other formats as implementation references.

## What the papers change

### A Pi tool return deserves its own benchmark

With exact prefix reuse, a tool result can add a few hundred tokens to a much longer history. Many distinct experts may be touched, yet only a few tokens need each rarely used expert. In Ostinato's DeepSeek-V4-Flash development traces for 128–511-token turns, a static pool holding **51.8% of expert bytes served 84.6% of routes**. The concentration varied by model. Measure both distinct bytes touched and the share of routes served from GPU memory on held-out tasks. [Ostinato, November 2026 preprint](https://arxiv.org/html/2611.11533v2)

This extends earlier work on placing popular experts and sending small activations to CPU workers. Start with static placement. Evaluate dynamic assignment and prefetch once the trace shows where requests wait. [Fiddler, ICLR 2025](https://proceedings.iclr.cc/paper_files/paper/2025/file/8cd1ce03ea58b3d7dfd809e4d42f08ea-Paper-Conference.pdf) · [HybriMoE, DAC 2025](https://62dac.conference-program.com/presentation/?id=RESEARCH1019&sess=sess113)

For a discrete GPU that must fetch every missing expert in its packed form, a lower bound on bytes transferred per pass is `max(0, distinct expert bytes touched − resident expert budget)`. Divide by measured transfer bandwidth to estimate the minimum link time. Some of that time can overlap computation. CPU execution of misses can avoid the weight transfer entirely. [Ostinato, §2](https://arxiv.org/html/2611.11533v2)

### Reuse a transferred expert across tokens

For prefill, group tokens by expert. Run lightly used misses on CPU and test staging the busiest ones into a bounded GPU buffer. Overlap copying the next group with executing the current group. Recycle a slot only after the last consumer finishes. A table from layer and expert ID to slot lets grouped kernels use the same layout across layers. [Wang et al., OSDI 2026](https://www.usenix.org/conference/osdi26/presentation/wang-wenxin) · [Adaptive Expert Assignment, October 2026 preprint](https://arxiv.org/abs/2610.23006) · [Hugging Face prototype](https://huggingface.co/blog/moe-expert-streaming)

During single-token decode, every selected expert receives one token. The useful question is which branch will finish last. Test a few splits of the misses between CPU work and upload plus GPU work. Bound speculative transfers by the time available to hide them. Count late and unused reads as costs. [FreeToken, August 2026 preprint](https://arxiv.org/abs/2608.16157) · [Ferry, December 2026 preprint](https://arxiv.org/abs/2612.14885)

### Keep placement portable and testable

- **Check numerical drift.** The same expert may produce different rounding on different devices. Force the same fixed prefixes through CPU, GPU, and split execution. Check router margins, logits, and reduction order. IsoMoE achieved bitwise agreement with specially matched kernels. Use Switchyard's [numerical checks](../benchmarks/methodology.md#numerical-checks) for general backends. [IsoMoE, November 2026 preprint](https://arxiv.org/abs/2611.27604)
- **Profile the hand-off.** Measure route dispatch, worker wake-up, and merge delays separately. A December study on Intel GPUs found that device-driven synchronization depended on memory visibility guarantees. Keep the initial hand-off explicit and test any device-specific shortcut on its backend. [Intel GPU study, December 2026 preprint](https://arxiv.org/abs/2612.10247)
- **Budget shared memory once.** On unified-memory hardware, duplicate weight copies consume the same physical capacity. Test a single-copy layout and measure contention. When the model exceeds physical memory, track SSD bytes and tail stalls separately. [Expert Tiering on Unified Memory, December 2026 preprint](https://arxiv.org/abs/2612.15161)
- **Revisit concurrency later.** Longer contexts consume KV space, and batching increases the union of selected experts. A useful batch size can shrink with context length. Evaluate elastic cache sizing when Switchyard supports multiple active requests. [BigRabbit, December 2026 preprint](https://arxiv.org/abs/2612.22935)
- **Separate quality tradeoffs.** LightMoE redirects some missing experts to similar ones. APRO-MoE keeps low-precision versions in memory and fetches refinements. Either would need task-quality evaluation alongside timing. Keep both outside the reference execution path. [LightMoE, Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.1062/) · [APRO-MoE, December 2026 preprint](https://arxiv.org/abs/2612.16084)

### Use resident experts to draft tokens

A fixed GPU pool could also propose tokens while the full model checks them. At batch size one on a 96 GB GPU, [RIVET, Table 1](https://arxiv.org/html/2612.01990v1) reports a 1.33× mean speedup for a six-expert draft and 1.40× for its adaptive method on Qwen3-30B-A3B. The layer-skipping Draft & Verify baseline ran at 0.70×. These results motivate a fixed expert-count control. The checkpoint and hardware differ from the Coder offload experiment.

[SpecMoE](https://arxiv.org/html/2604.10152v1) explores reusing resident experts to defer weight transfers. When Switchyard executes misses on CPU, the relevant cost includes the CPU work and time spent waiting for it. Measure how many **distinct** experts the target needs for a whole proposal block. Compare [verified drafts](inference-options.md#verify-a-cheaper-draft) with ordinary decode at the same memory cap, including any experts displaced by the extra KV cache.

## First measurements

1. **Calculate capacity.** Subtract dense weights, KV at the requested context, scratch, transfers, and safety margin from usable device memory. Report the fraction of routed expert bytes that fits. Check host residency separately. Include CPU-only and fully GPU-resident controls where feasible.
2. **Collect a trace on CPU.** For each layer and prompt chunk or decode step, record selected IDs, tokens per expert, and packed bytes. Replay whole-layer, uniform, frequency-based, and least-recently-used placements under several artificial caps. Use separate calibration and evaluation prompts. Replay estimates traffic. Measure timing on hardware.
3. **Calibrate on the host.** For actual expert shapes and quantizations, time CPU execution, resident GPU execution, upload plus execution, and overlapping CPU work with transfers. Sweep tokens per expert and CPU thread counts. Pick the split with the lowest measured time through the final merge.
4. **Run the [benchmark protocol](../benchmarks/methodology.md#benchmark-protocol).** Measure initial prompt, decode, and tool return with prefix reuse off and on. Record first-token latency, p95 token gaps, total task time, traffic, and peak memory. Prefer fixed placement when dynamic scheduling fails to improve repeatable user-visible latency.

Artificial memory caps test capacity sensitivity on a single host. Other CPUs, memory controllers, interconnects, and unified-memory systems need their own measurements.
