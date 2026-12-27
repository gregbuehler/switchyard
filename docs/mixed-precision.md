# Mixed-precision MoE inference

**Proposal.** Can Switchyard retain most of the quality of Q6_K experts at a cost closer to Q4_K? Start with one fixed precision per routed layer, selected offline. Switching expert weights changes the inference target. It requires a separate model identity and quality checks. There is no multi-file loader, precision map or serving flag today.

## First experiment

1. Verify both exports came from the same checkpoint revision and conversion lineage. Record source digests and check architecture, active layer IDs, expert order, tokenizer, special IDs, tensor names, dimensions, layouts and individual tensor types. Matching shapes or router fingerprints alone cannot prove expert identity. Reject an incompatible pair before allocating weights.
2. Keep the base tokenizer, template, embeddings, attention, norms, routers and output head fixed. Keep native top-k, activation mode and KV precision identical. Choose the gate, up and down tensors for **all experts in one layer** together. A file name such as Q4_K_M describes a mixture. Inspect every selected tensor.
3. Resolve an immutable map from each tensor name to a source file, tensor descriptor and packed byte count. Have planning and loading consume the same map. [Gguf.ReadExpertMatrix](../src/Switchyard/Gguf.cs) already reads one expert slice at a time. [DenseModel.LoadExperts](../src/Switchyard/DenseModel.cs) currently reads all slices from one file. Open both files and read only selected slices, accounting for both exports on disk and only selected weights in RAM.
4. Test all-base, all-donor-experts and one-layer maps against independently assembled single-file controls on the same backend. The donor control must contain the base's shared weights. An unmodified donor export is valid only when those shared weights are identical. Check planned bytes against allocations and compare logits and greedy IDs at fixed prefixes. Include both file digests and the resolved map in model and cache identity.

## Compare equal memory budgets

The [reference Coder model](design.md#worked-example) has 48 layers, 128 experts per layer and three matrices with 2,048 × 768 weights per expert. All 144 routed tensors use Q4_K. Each layer holds 2,359,296 groups of 256 weights. These estimates use the [GGML block layouts](https://github.com/ggml-org/llama.cpp/blob/b13729/ggml/src/ggml-common.h) and exclude shared weights, KV, alignment, workspace and any device copy.

| Expert encoding | Bytes per 256 weights | MiB per layer | GiB for all experts |
| --- | ---: | ---: | ---: |
| Q8_0 | 272 | 612 | 28.69 |
| Q6_K | 210 | 472.5 | 22.15 |
| Q5_K | 176 | 396 | 18.56 |
| Q4_K | 144 | 324 | 15.19 |
| Q3_K, proposed | 110 | 247.5 | 11.60 |

**Start with four promotions.** Promoting four layers from Q4_K to Q6_K costs 594 MiB in host weights. Compare four high-sensitivity layers with several random four-layer maps and the original model. Keeping every other layer at Q4_K sets a lower bound on storage. Reducing the original footprint requires a smaller encoding, such as Q3_K.

**Then compare with uniform Q5_K.** Using Q6_K for 23 sensitive layers and Q4_K for the other 25 costs 18.523 GiB, exactly 40.5 MiB less than uniform Q5_K. Include a verified Q5_K export with the same shared weights in this comparison. Check both quality and elapsed time at the same device budget.

## Measure sensitivity

Start from the higher-precision expert reference. Substitute one layer's expert tensors at a time while replaying identical prefixes. Measure next-token loss, output-distribution divergence, expert output error and changes in downstream top-k membership. Record activation frequency and router weights separately. A rare expert can matter disproportionately for a language or task. [Saved route counts](placement.md#trace-files) alone cannot measure sensitivity.

Rank downgrades by measured quality cost per byte saved. Re-evaluate combined maps because errors can interact. Freeze the selection and task thresholds before testing held-out code, reasoning, chat and supported tool tasks. Report exact answers or executable checks, truncations, generated tokens and time per successful answer, including failures in elapsed time. Compare the original target and variants using the [evaluation protocol](plan.md#optional-inference-experiments).

## Separate precision from placement

First compare on CPU or with a static set of GPU expert IDs feasible for every map. Then retune [placement](placement.md) at the same host and GPU caps. A fixed cap can fit fewer promoted experts. Track actual resident weights, GPU assignment share, transfers, prefill, [sustained decode](sustained-moe.md), p95 gaps and time per success. The current CUDA single-token paths specialize Q8_0 projections and Q4_K experts. Q5_K and Q6_K use general kernels, so storage alone cannot predict speed.

[Rolling placement](../src/Switchyard/Cuda/RollingRouting.cs) exchanges slots within a layer. [Adaptive placement](../src/Switchyard/Cuda/CudaAdaptive.cs) matches total aligned expert sizes across layers. Preserve each expert's precision on both CPU and GPU. Recheck per-layer costs, slot compatibility and [grouped CUDA](../src/Switchyard/Cuda/CudaExecution.cs) input rounding when changing precision.

## Later experiments

- Select gate, up and down precision separately. Per-expert selection within a fused tensor would also require per-slice source metadata or a new storage representation. Audit CPU batching, CUDA grouping and memory estimates first.
- Add Q3_K decoding and numerical tests on each supported backend before evaluating that encoding.
- Consider a versioned calibration profile containing source identities, tensor selection, calibration provenance, precision, memory assumptions and held-out results.

[Mixture-Compressor](https://arxiv.org/abs/2410.06270) motivates combining reconstruction error with routing statistics. [MxMoE](https://proceedings.mlr.press/v267/duanmu25a.html) studies sensitivity and hardware cost together. The proposed comparisons use Switchyard's workloads and execution paths.
