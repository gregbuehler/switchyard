# Mixed-precision MoE inference

**Experimental, opt-in.** Use `--expert-map FILE` with a local Qwen3MoE `plan`, `bench`, `run` or `serve`. Switchyard takes all routed gate, up and down matrices in each selected layer from the donor GGUF. The base supplies the remaining experts and all shared weights, routers, tokenizer and chat template. Top-k, activation precision, KV and placement remain separate choices. Without a map Switchyard opens only the requested GGUF.

## Try a map

The [reference map](../tests/mixed-precision/reference.json) pairs the [GGML Q4_K_M base](https://huggingface.co/ggml-org/Qwen3-Coder-30B-A3B-Instruct-GGUF/blob/ef85c7f175f00be8af4e1de0c14e59ce7e5d0db3/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf) with the [LM Studio Q6_K donor](https://huggingface.co/lmstudio-community/Qwen3-Coder-30B-A3B-Instruct-GGUF/blob/1f4ceb1041258b3fbfe59e1175d1321c6b41863b/Qwen3-Coder-30B-A3B-Instruct-Q6_K.gguf). Put both files under `models/` with the published filenames. The pair needs 43.09 GB on disk. The [four-layer map](../tests/mixed-precision/four.json) selects layers 2, 4, 6 and 46, counting from zero.

```sh
model=models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf
t=tests/mixed-precision
switchyard plan "$model" --expert-map "$t/four.json" --cuda-mib 6144
switchyard run "$model" "Write a C# iterator." --chat --expert-map "$t/four.json"
switchyard serve "$model" --model-id coder --expert-map "$t/four.json" --monitor
```

The [loader](../src/Switchyard/ExpertMap.cs) reads a version 1 JSON object. The required fields are `version`, `baseSha256`, `donorSha256`, `donor` (relative paths resolve beside the map) and `donorLayers` (unique original layer IDs). An empty list keeps every base expert. Selecting every layer still retains the base's shared weights. The CLI appends a stable `-mix-…` suffix to the model ID, including a custom `--model-id`. Both digests and the sorted selection contribute to that suffix. Discover the served ID with `/v1/models`. Each service instance owns its own prompt cache. Skip, loop and draft modes cannot be combined with a map.

Opening a map checks the normalized configuration, tensor names, shapes and bounds, supported encodings, tokenizer inputs and router digest. It streams both entire files to verify SHA-256 before allocating model weights, even for `plan`. This costs tens of seconds on the test host. After verification, [loading](../src/Switchyard/DenseModel.cs), host memory estimates and [CUDA placement](../src/Switchyard/Cuda/CudaPlacementPreview.cs) use the same per-layer sources. Only the selected weights need to stay resident in normal inference.

**Source caveat.** Both releases name Qwen3-Coder-30B-A3B-Instruct. Their chat templates and legacy feed-forward sizes differ. Both describe 768-wide routed experts. All 579 tensor names and shapes, active tokenizer settings and 48 routers matched. In a separate check, we decoded four 256-weight blocks per expert matrix (indices 1031, 2442, 3853 and 5264). Across 18,432 pairs, the minimum cosine similarity was 0.9943 and the mean was 0.9972. Shifting the donor expert index by one modulo 128 gave a mean of 0.0019. This supports aligned expert IDs. The exact upstream revision and conversion history remain unverified. Use known compatible exports. Matching routers and file hashes alone cannot establish equivalent expert order.

## Calibrate and compare

Use short JSON arrays of raw texts. Each string starts with fresh KV. The CPU [sweep](../src/Switchyard/ExpertSweep.cs) scores every token after the first against its actual prefix. Starting from the reference, it restores a single layer to base precision, scores all prefixes again and returns that layer to the reference. It reuses packed trial buffers. Allow extra RAM for the trial layer, logits and observations, roughly 1 MiB per scored position for this model. Keep calibration and held-out examples separate. Use a new path for every report and generated map.

```sh
switchyard bench "$model" --expert-map "$t/reference.json" --expert-sweep "$t/calibration.json" \
  --threads 8 --activations q8 --monitor --report scores.json

python3 "$t/select_layers.py" "$t/reference.json" scores.json candidate.json --keep 4
python3 "$t/select_layers.py" "$t/reference.json" scores.json control1.json --keep 4 --seed 41
python3 "$t/select_layers.py" "$t/reference.json" scores.json control2.json --keep 4 --seed 42

switchyard bench "$model" --expert-map "$t/reference.json" --expert-sweep "$t/heldout.json" \
  --compare-maps candidate.json,control1.json,control2.json \
  --threads 8 --activations q8 --monitor --report comparison.json

switchyard bench "$model" --expert-map candidate.json --tasks tests/qwen-answers.json \
  --threads 8 --activations q8 --temperature 0 --effort none --max-tokens 32 --report answers.json
```

The sweep reports mean KL divergence from the reference distribution to the trial distribution, next-token loss and its change in nats per token, argmax changes, routed output RMSE, changed downstream top-k sets, bytes saved, selection counts and summed routing weights. It includes file and corpus hashes and omits raw prompts. The [selector](../tests/mixed-precision/select_layers.py) keeps the layers with the greatest mean KL per byte saved. A seed produces a random control of the same layer count. Equal layer counts imply equal memory only when all promotions cost the same.

`--compare-maps` replaces individual downgrades with whole-map comparisons on identical held-out prefixes. The reference provides the verified GGUFs. All candidate maps must pin those same files and select a subset of the reference layers. The all-base control is included automatically. KL measures closeness to the reference. Lower next-token loss measures better prediction of the supplied text. Test actual answers separately because errors can interact and the reference can be wrong.

## First measurements

The [calibration summary](../tests/mixed-precision/scores-summary.json) covers 47 scored positions across four texts. It preserves per-layer statistics and replaces the long per-expert arrays with counts of distinct experts used. Downgrading layer 46 had the largest effect (mean KL 0.25057), followed by layers 2, 4 and 6. We fixed that selection before the [held-out comparison](../tests/mixed-precision/comparison.json) on eight other texts. The reference uses Q6_K for every expert and the original Q4_K_M shared tensors throughout.

| Expert selection | Host weights, MiB | KL from reference | Next-token loss, nats | Changed argmax out of 262 |
| --- | ---: | ---: | ---: | ---: |
| Base Q4_K | 17,149 | 0.08134 | 1.42865 | 18 |
| Selected 2, 4, 6, 46 | 17,743 | 0.00933 | 1.37751 | 8 |
| Seed 41, layers 10, 14, 21, 24 | 17,743 | 0.07871 | 1.42797 | 15 |
| Seed 42, layers 1, 7, 40, 47 | 17,743 | 0.07821 | 1.42032 | 14 |
| All Q6_K experts | 24,277 | 0 | 1.36634 | 0 |

Four selected layers reduced divergence by 88.5% relative to base and used 6,534 MiB less host weight storage than the reference. Both random controls were much closer to base. These 262 positions form a small exploratory sample with correlated tokens within each example. The results do not establish a general quality gain.

The initial sweep allocated another set of packed buffers on each layer trial. Working set reached at least 36,525 MiB before collection. Reusing those buffers kept the repeat sweep at a measured peak of 25,820 MiB and produced a byte-identical score report across all 48 layers. This memory measurement covers offline calibration.

### Answer quality and cost

All five configurations got the same seven [short answers](../tests/qwen-answers.json) correct, truncated tasks 4 and 6 and missed task 7. This test used a Windows Ryzen 7 5800X3D, eight CPU threads, AVX2, Q8 activations, FP32 KV, batch 32, greedy direct answers and a 32-token output cap. Each configuration ran in its own process with monitoring enabled. Time per success includes failures and excludes startup and warm-up.

| Expert selection | Generated tokens | Seconds per success | Peak working set, MiB | Map open and verification, s | Weight load, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base Q4_K | 94 | 2.110 | 17,467 | — | 14.74 |
| Selected four | 94 | 2.093 | 18,087 | 25.60 | 13.20 |
| Seed 41 | 94 | 2.046 | 18,086 | 30.65 | 13.00 |
| Seed 42 | 94 | 2.046 | 18,087 | 30.68 | 13.08 |
| All Q6_K experts | 93 | 2.382 | 24,623 | 30.66 | 10.98 |

The small timing differences among four-layer maps are inconclusive. File caching was uncontrolled. Map validation alone takes longer than answering all ten questions here, so repeated one-shot loads are expensive.

### CUDA decode

We repeated the [C# sorting prefix](sustained-moe.md#reproduce) with the same saved route counts, rolling placement and a 6,144 MiB CUDA weight cap on an RTX 3080. Each process did one warm-up and one profiled run with `--monitor`. Both generated the same completion text after trimming outer whitespace. Each run matched its own warm-up for all 257 token IDs.

| Expert selection | GPU weights, MiB | Resident experts | First token, ms | Decode, tokens/s | p95 gap, ms | Last 64 steps on GPU | Sent in last 64 steps, MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Q4_K | 6,143.92 | 1,940 | 385 | 41.03 | 29.8 | 73.7% | 427 |
| Selected four | 6,142.66 | 1,868 | 418 | 38.87 | 31.5 | 72.7% | 471 |

The GPU percentages count expert assignments. With this cap the mixed run held 72 fewer experts and took 5.3% off the measured decode rate. This is one workload and one measurement per configuration. Keep the original single-file default while testing longer code tasks, a larger held-out corpus and a one-layer control for layer 46.

The [CPU fixtures](../tests/Switchyard.Tests/ExpertMapTests.cs) compare all-base, one-layer and all-donor-expert maps against independently assembled single-file controls with the base output head. They check storage, CUDA placement previews, logits and greedy outputs. The [CUDA test](../tests/Switchyard.Tests/CudaTests.cs) also compares a mixed map under partial residency. These controlled tests use small synthetic GGUFs.

## Compare equal memory budgets

The [reference Coder model](design.md#worked-example) has 48 layers, 128 experts per layer and three matrices with 2,048 × 768 weights per expert. All 144 routed tensors use Q4_K. Each layer holds 2,359,296 groups of 256 weights. These estimates use the [GGML block layouts](https://github.com/ggml-org/llama.cpp/blob/b13729/ggml/src/ggml-common.h) and exclude shared weights, KV, alignment, workspace and any device copy.

| Expert encoding | Bytes per 256 weights | MiB per layer | GiB for all experts |
| --- | ---: | ---: | ---: |
| Q8_0 | 272 | 612 | 28.69 |
| Q6_K | 210 | 472.5 | 22.15 |
| Q5_K | 176 | 396 | 18.56 |
| Q4_K | 144 | 324 | 15.19 |
| Q3_K, proposed | 110 | 247.5 | 11.60 |

**Four promotions.** Promoting four layers from Q4_K to Q6_K costs 594 MiB in host weights. Keeping every other layer at Q4_K sets a lower bound on storage. Reducing the original footprint requires a smaller encoding, such as Q3_K.

**Possible comparison with uniform Q5_K.** Using Q6_K for 23 sensitive layers and Q4_K for the other 25 costs 18.523 GiB, exactly 40.5 MiB less than uniform Q5_K. Include a verified Q5_K export with the same shared weights in this comparison. Check both quality and elapsed time at the same device budget.

## Separate precision from placement

First compare on CPU or with a static set of GPU expert IDs feasible for every map. Then retune [placement](placement.md) at the same host and GPU caps. A fixed cap can fit fewer promoted experts. Track actual resident weights, GPU assignment share, transfers, prefill, [sustained decode](sustained-moe.md), p95 gaps and time per success. The current CUDA single-token paths specialize Q8_0 projections and Q4_K experts. Q5_K and Q6_K use general kernels, so storage alone cannot predict speed.

[Rolling placement](../src/Switchyard/Cuda/RollingRouting.cs) exchanges slots within a layer. [Adaptive placement](../src/Switchyard/Cuda/CudaAdaptive.cs) matches total aligned expert sizes across layers. Preserve each expert's precision on both CPU and GPU. Recheck per-layer costs, slot compatibility and [grouped CUDA](../src/Switchyard/Cuda/CudaExecution.cs) input rounding when changing precision.

## Later experiments

- Select gate, up and down precision separately. Per-expert selection within a fused tensor would also require per-slice source metadata or a new storage representation. Audit CPU batching, CUDA grouping and memory estimates first.
- Add Q3_K decoding and numerical tests on each supported backend before evaluating that encoding.
- Consider a versioned calibration profile containing source identities, tensor selection, calibration provenance, precision, memory assumptions and held-out results.

[Mixture-Compressor](https://arxiv.org/abs/2410.06270) motivates combining reconstruction error with routing statistics. [MxMoE](https://proceedings.mlr.press/v267/duanmu25a.html) studies sensitivity and hardware cost together. The proposed comparisons use Switchyard's workloads and execution paths.
