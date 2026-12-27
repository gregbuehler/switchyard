# Mixed-precision MoE inference

**Experimental, opt-in.** Use `--expert-map FILE` with a local Qwen3MoE `plan`, `bench`, `run` or `serve`. Switchyard takes all routed gate, up and down matrices in each selected layer from the donor GGUF. The base supplies the remaining experts and all shared weights, routers, tokenizer and chat template. Top-k, activation precision, KV and placement remain separate choices. Without a map Switchyard opens only the requested GGUF.

## Try a map

The [reference map](../../tests/mixed-precision/reference.json) pairs the [GGML Q4_K_M base](https://huggingface.co/ggml-org/Qwen3-Coder-30B-A3B-Instruct-GGUF/blob/ef85c7f175f00be8af4e1de0c14e59ce7e5d0db3/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf) with the [LM Studio Q6_K donor](https://huggingface.co/lmstudio-community/Qwen3-Coder-30B-A3B-Instruct-GGUF/blob/1f4ceb1041258b3fbfe59e1175d1321c6b41863b/Qwen3-Coder-30B-A3B-Instruct-Q6_K.gguf). Put both files under `models/` with the published filenames. The pair needs 43.09 GB on disk. The [four-layer map](../../tests/mixed-precision/four.json) selects layers 2, 4, 6 and 46, counting from zero.

```sh
model=models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf
t=tests/mixed-precision
switchyard plan "$model" --expert-map "$t/four.json" --cuda-mib 6144
switchyard run "$model" "Write a C# iterator." --chat --expert-map "$t/four.json"
switchyard serve "$model" --model-id coder --expert-map "$t/four.json" --monitor
```

The [loader](../../src/Switchyard/Gguf/ExpertMap.cs) reads a version 1 JSON object. The required fields are `version`, `baseSha256`, `donorSha256`, `donor` (relative paths resolve beside the map) and `donorLayers` (unique original layer IDs). An empty list keeps every base expert. Selecting every layer still retains the base's shared weights. The CLI appends a stable `-mix-…` suffix to the model ID, including a custom `--model-id`. Both digests and the sorted selection contribute to that suffix. Discover the served ID with `/v1/models`. Each service instance owns its own prompt cache. Skip, loop and draft modes cannot be combined with a map.

Opening a map checks the normalized configuration, tensor names, shapes and bounds, supported encodings, active tokenizer inputs and router digest. The runner uses unpadded sequences. A different donor padding ID is allowed. The base retains its ID in the packed file. It streams both entire files to verify SHA-256 before allocating model weights, even for `plan`. This costs tens of seconds on the test host. After verification, [loading](../../src/Switchyard/Runtime/TransformerModel.cs), host memory estimates and [CUDA placement](../../src/Switchyard/Cuda/CudaPlacementPreview.cs) use the same per-layer sources. Only the selected weights need to stay resident in normal inference.

**Source caveat.** Both releases name Qwen3-Coder-30B-A3B-Instruct. Their chat templates and legacy feed-forward sizes differ. Both describe 768-wide routed experts. All 579 tensor names and shapes, active tokenizer settings and 48 routers matched. In a separate check, we decoded four 256-weight blocks per expert matrix (indices 1031, 2442, 3853 and 5264). Across 18,432 pairs, the minimum cosine similarity was 0.9943 and the mean was 0.9972. Shifting the donor expert index by one modulo 128 gave a mean of 0.0019. This supports aligned expert IDs. The exact upstream revision and conversion history remain unverified. Use known compatible exports. Matching routers and file hashes alone cannot establish equivalent expert order.

## Calibrate and compare

Use short JSON arrays of raw texts. Each string starts with fresh KV. The CPU [sweep](../../src/Switchyard/Benchmarks/ExpertSweep.cs) scores every token after the first against its actual prefix. Starting from the reference, it restores a single layer to base precision, scores all prefixes again and returns that layer to the reference. It reuses packed trial buffers. Allow extra RAM for the trial layer, logits and observations, roughly 1 MiB per scored position for this model. Keep calibration and held-out examples separate. Use a new path for every report and generated map.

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

The sweep reports mean KL divergence from the reference distribution to the trial distribution, next-token loss and its change in nats per token, argmax changes, routed output RMSE, changed downstream top-k sets, bytes saved, selection counts and summed routing weights. It includes file and corpus hashes and omits raw prompts. The [selector](../../tests/mixed-precision/select_layers.py) keeps the layers with the greatest mean KL per byte saved. A seed produces a random control of the same layer count. Equal layer counts imply equal memory only when all promotions cost the same.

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

[Forward selection](../../src/Switchyard/Benchmarks/ExpertSelection.cs) starts with every base expert. It tries each remaining candidate in combination with all previous winners, resetting KV at each text. Each round keeps the largest positive decrease in calibration loss per additional MiB, breaking ties by lower layer ID. It stops at the requested maximum or when no candidate improves loss. A candidate must increase packed storage. This greedy method can miss a pair that helps only when promoted together. The report lists all trials, added bytes and winners. Use fresh evaluation data before choosing a default.

[Pack](../../src/Switchyard/Gguf/GgufPack.cs) verifies both sources, writes a temporary GGUF v3 alongside the requested output, checks its layout and identity, then renames it without overwriting an existing file. It copies encoded tensors directly and preserves base metadata except for the original file type label. The embedded `switchyard.expert_map` records the selection and source hashes without paths. A standalone file retains the same served ID suffix and requires neither source at runtime. It cannot take another map. Its metadata records provenance only. Check the exported file itself when transporting it. Normal startup reads its header and loads weights without rehashing both source files.

## Measurements

See [expert precision comparisons](../benchmarks/expert-precision.md) for the test setups, results and limitations.

## Compare equal memory budgets

The [reference Coder model](../architecture/runtime.md#worked-example) has 48 layers, 128 experts per layer and three matrices with 2,048 × 768 weights per expert. All 144 routed tensors use Q4_K. Each layer holds 2,359,296 groups of 256 weights. These estimates use the [GGML block layouts](https://github.com/ggml-org/llama.cpp/blob/b13729/ggml/src/ggml-common.h) and exclude shared weights, KV, alignment, workspace and any device copy.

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

First compare on CPU or with a static set of GPU expert IDs feasible for every map. Then retune [placement](placement.md) at the same host and GPU caps. A fixed cap can fit fewer promoted experts. Track actual resident weights, GPU assignment share, transfers, prefill, [sustained decode](../benchmarks/archive/sustained-moe.md), p95 gaps and time per success. The current CUDA single-token paths specialize Q8_0 projections and Q4_K and Q6_K experts. Q5_K uses general kernels, so storage alone cannot predict speed.

[Rolling placement](../../src/Switchyard/Cuda/RollingRouting.cs) exchanges slots within a layer. [Adaptive placement](../../src/Switchyard/Cuda/CudaAdaptive.cs) matches total aligned expert sizes across layers. Preserve each expert's precision on both CPU and GPU. Recheck per-layer costs, slot compatibility and [grouped CUDA](../../src/Switchyard/Cuda/CudaExecution.cs) input rounding when changing precision.

## Later experiments

- Select gate, up and down precision separately. Per-expert selection within a fused tensor would also require per-slice source metadata or a new storage representation. Audit CPU batching, CUDA grouping and memory estimates first.
- Consider a versioned calibration profile containing source identities, tensor selection, calibration provenance, precision, memory assumptions and held-out results.

[Mixture-Compressor](https://arxiv.org/abs/2410.06270) motivates combining reconstruction error with routing statistics. [MxMoE](https://proceedings.mlr.press/v267/duanmu25a.html) studies sensitivity and hardware cost together. The proposed comparisons use Switchyard's workloads and execution paths.
