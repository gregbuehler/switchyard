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

Opening a map checks the normalized configuration, tensor names, shapes and bounds, supported encodings, active tokenizer inputs and router digest. The runner uses unpadded sequences. A different donor padding ID is allowed. The base retains its ID in the packed file. It streams both entire files to verify SHA-256 before allocating model weights, even for `plan`. This costs tens of seconds on the test host. After verification, [loading](../src/Switchyard/DenseModel.cs), host memory estimates and [CUDA placement](../src/Switchyard/Cuda/CudaPlacementPreview.cs) use the same per-layer sources. Only the selected weights need to stay resident in normal inference.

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

## Select and pack

Use a shortlist from the sensitivity sweep or the complete reference as the candidate set. Run the following from the repository root, using the two GGUFs above.

```sh
model=models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf
t=tests/mixed-precision
switchyard bench "$model" --expert-map "$t/four.json" --expert-sweep "$t/calibration.json" \
  --select-layers 2 --threads 8 --activations q8 --output chosen.json --report selection.json
switchyard pack "$model" --expert-map chosen.json --output mixed.gguf
switchyard inspect mixed.gguf
switchyard bench mixed.gguf --threads 8 --activations q8 --tasks tests/qwen-quality.json \
  --temperature 0 --effort none --max-tokens 64 --report mixed-answers.json
```

[Forward selection](../src/Switchyard/ExpertSelection.cs) starts with every base expert. It tries each remaining candidate in combination with all previous winners, resetting KV at each text. Each round keeps the largest positive decrease in calibration loss per additional MiB, breaking ties by lower layer ID. It stops at the requested maximum or when no candidate improves loss. A candidate must increase packed storage. This greedy method can miss a pair that helps only when promoted together. The report lists all trials, added bytes and winners. Use fresh evaluation data before choosing a default.

[Pack](../src/Switchyard/GgufPack.cs) verifies both sources, writes a temporary GGUF v3 alongside the requested output, checks its layout and identity, then renames it without overwriting an existing file. It copies encoded tensors directly and preserves base metadata except for the original file type label. The embedded `switchyard.expert_map` records the selection and source hashes without paths. A standalone file retains the same served ID suffix and requires neither source at runtime. It cannot take another map. Its metadata records provenance only. Check the exported file itself when transporting it. Normal startup reads its header and loads weights without rehashing both source files.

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

## Forward selection results

We used the four-layer shortlist as candidates and replayed the original 47 calibration positions. The [round-by-round report](../tests/mixed-precision/selection.json) records all ten trials. The first two promotions accounted for 95.8% of the calibration loss improvement over the base. The [two-layer map](../tests/mixed-precision/two.json) keeps 2 and 46 at Q6_K for an additional 297 MiB. Both the two- and four-layer exports preserve their source map IDs. Header reads took 0.10–0.11 s on this host. This excludes the one-time packing pass and all weight loads.

| Layer added | Loss after addition, nats/token | Change from previous round |
| --- | ---: | ---: |
| Base | 2.54938 | — |
| 46 | 2.45768 | −0.09171 |
| 2 | 2.39110 | −0.06658 |
| 4 | 2.38842 | −0.00268 |
| 6 | 2.38412 | −0.00430 |

On the earlier 262 positions, the two-layer model scored 1.37133 nats/token compared with 1.37751 for four layers and 1.42865 for base. Those positions were already used to explore subsets. We tested a [new set of 24 tasks](../tests/qwen-quality.json) separately. With the same eight-thread CPU settings as above and a 64-token cap, all three answered the same 17 correctly, truncated two, and spent 203 of 284 generated tokens on failures. The repetition heuristic flagged no tails. Each model ran once. The small timing differences do not establish a speed ranking.

| Target | Weight load, s | Peak working set, MiB | Seconds per success | Tokens per success |
| --- | ---: | ---: | ---: | ---: |
| Base | 16.10 | 17,606 | 2.33 | 16.7 |
| Packed two | 14.46 | 17,904 | 2.27 | 16.7 |
| Packed four | 14.65 | 18,201 | 2.43 | 16.7 |

### Q6_K decode and placement

For the [same 257-token C# run](sustained-moe.md#reproduce) we kept the 6,144 MiB device weight cap, trace, Q8 activations and eight CPU threads fixed on the Ryzen 7 5800X3D and RTX 3080. Every row below uses the same two-layer GGUF. Each row summarizes three separate process launches, one profiled completion after warm-up per launch. All runs matched their own warm-up IDs and produced identical trimmed text across configurations. A separate base Q4_K check reached 41.80 tokens/s.

| Build and placement | Median decode, tokens/s | Range | Median p95 gap, ms | GPU experts | Sent in 256 steps, MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 991d2b1 rolling | 41.04 | 40.99–41.22 | 30.2 | 1,903 | 3,053 |
| Q6_K specialization, rolling | 41.38 | 40.72–41.52 | 30.0 | 1,903 | 3,053 |
| Q6_K specialization, [cost](placement.md#measured-costs) | 41.19 | 41.05–41.21 | 30.0 | 1,915 | 3,019 |

An isolated GPU check used eight Q6_K experts, 2,048 input channels, 768 hidden channels, a single Q8-rounded input and synchronized output. We swapped only the embedded PTX between builds. Median time per group fell from 232.07 to 102.94 µs. Each build ran three times, each time taking the median of 31 batches of 100 groups after four warm-up batches. Output bytes matched. Only two layers use that path in the full model. The end-to-end ranges overlap. Measured placement reduced traffic by about 1.1% versus rolling here. Both mixed precision and measured placement remain opt-in.

## Q3_K on a smaller memory budget

The [Unsloth Q3_K_S export](https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/blob/b17cb02dd882d5b6ab62fc777ad2995f19668350/Qwen3-Coder-30B-A3B-Instruct-Q3_K_S.gguf) has 337 Q3_K tensors including all 144 routed tensors, 241 F32 tensors and one Q6_K tensor. The [pinned files](plan.md#reference-artifacts) come from different publishers and also differ in shared weights. Comparing them measures the complete exports. It cannot isolate the effect of expert precision.

We ran the [24 tasks](../tests/qwen-quality.json) once per export on the same Windows CPU as above, with eight threads, Q8 activations, FP32 KV, greedy direct answers and a 64-token limit. Peak process memory includes runtime overhead. Total answer time includes failures and excludes warm-up and loading. File cache state was uncontrolled.

| Model | Correct | Truncated | Generated | Seconds per success | Tokens per success | Peak working set, MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M | 17/24 | 2 | 284 | 2.338 | 16.7 | 17,606 |
| Q3_K_S | 15/24 | 1 | 230 | 2.549 | 15.3 | 13,140 |
| Q3_K_S with two Q6_K layers | 15/24 | 1 | 227 | 2.594 | 15.1 | 13,617 |

Q3_K_S used 25% less peak memory and produced fewer tokens. It missed an instruction task and a code-reading task that Q4_K_M solved. On this small suite, Q4_K_M had the better time per correct answer. [Sustained GPU decode](sustained-moe.md#predictive-prefetch-and-q3_k) measures a different workload.

```sh
model=models/Qwen3-Coder-30B-A3B-Instruct-Q3_K_S.gguf
switchyard bench "$model" --threads 8 --activations q8 --tasks tests/qwen-quality.json \
  --temperature 0 --effort none --max-tokens 64 --monitor --port 18086 --report q3-quality.json
```

### Two Q6_K layers on the Q3_K base

The [two-layer Q3 map](../tests/mixed-precision/q3-two.json) uses the same Q6_K donor and layer IDs 2 and 46 chosen in the Q4 experiment. These choices have yet to be calibrated for Q3. They add 450 MiB of host weights. The Q3 base sets the unused padding ID to 151654 and the donor sets it to 151643. The active tokenizer inputs and all router weights matched. Sampling the same four blocks as above in all 768 expert matrices in those two layers gave a minimum cosine similarity of 0.9850 and mean of 0.9887. The mean for shifted expert IDs was 0.000003.

Every task had the same outcome as the Q3 base. Verifying both sources added 23.22 seconds before loading. This pair provides no evidence of a quality improvement on these tasks.

```sh
switchyard bench "$model" --expert-map tests/mixed-precision/q3-two.json \
  --threads 8 --activations q8 --tasks tests/qwen-quality.json --temperature 0 --effort none \
  --max-tokens 64 --monitor --port 18086 --report q3-two-quality.json
```

## Compare equal memory budgets

The [reference Coder model](design.md#worked-example) has 48 layers, 128 experts per layer and three matrices with 2,048 × 768 weights per expert. All 144 routed tensors use Q4_K. Each layer holds 2,359,296 groups of 256 weights. These estimates use the [GGML block layouts](https://github.com/ggml-org/llama.cpp/blob/b13729/ggml/src/ggml-common.h) and exclude shared weights, KV, alignment, workspace and any device copy.

| Expert encoding | Bytes per 256 weights | MiB per layer | GiB for all experts |
| --- | ---: | ---: | ---: |
| Q8_0 | 272 | 612 | 28.69 |
| Q6_K | 210 | 472.5 | 22.15 |
| Q5_K | 176 | 396 | 18.56 |
| Q4_K | 144 | 324 | 15.19 |
| Q3_K | 110 | 247.5 | 11.60 |

**Four promotions.** Promoting four layers from Q4_K to Q6_K costs 594 MiB in host weights. Keeping every other layer at Q4_K sets a lower bound on storage. Reducing the original footprint requires a smaller encoding, such as Q3_K.

**Possible comparison with uniform Q5_K.** Using Q6_K for 23 sensitive layers and Q4_K for the other 25 costs 18.523 GiB, exactly 40.5 MiB less than uniform Q5_K. Include a verified Q5_K export with the same shared weights in this comparison. Check both quality and elapsed time at the same device budget.

## Separate precision from placement

First compare on CPU or with a static set of GPU expert IDs feasible for every map. Then retune [placement](placement.md) at the same host and GPU caps. A fixed cap can fit fewer promoted experts. Track actual resident weights, GPU assignment share, transfers, prefill, [sustained decode](sustained-moe.md), p95 gaps and time per success. The current CUDA single-token paths specialize Q8_0 projections and Q4_K and Q6_K experts. Q5_K uses general kernels, so storage alone cannot predict speed.

[Rolling placement](../src/Switchyard/Cuda/RollingRouting.cs) exchanges slots within a layer. [Adaptive placement](../src/Switchyard/Cuda/CudaAdaptive.cs) matches total aligned expert sizes across layers. Preserve each expert's precision on both CPU and GPU. Recheck per-layer costs, slot compatibility and [grouped CUDA](../src/Switchyard/Cuda/CudaExecution.cs) input rounding when changing precision.

## Later experiments

- Select gate, up and down precision separately. Per-expert selection within a fused tensor would also require per-slice source metadata or a new storage representation. Audit CPU batching, CUDA grouping and memory estimates first.
- Consider a versioned calibration profile containing source identities, tensor selection, calibration provenance, precision, memory assumptions and held-out results.

[Mixture-Compressor](https://arxiv.org/abs/2410.06270) motivates combining reconstruction error with routing statistics. [MxMoE](https://proceedings.mlr.press/v267/duanmu25a.html) studies sensitivity and hardware cost together. The proposed comparisons use Switchyard's workloads and execution paths.
