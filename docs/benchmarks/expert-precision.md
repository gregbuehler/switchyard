# Expert precision comparisons

Use the [mixed-precision guide](../guides/mixed-precision.md) for the calibration commands, pinned models and definitions. The results below apply to those artifacts and test conditions.

## First measurements

The [calibration summary](../../tests/mixed-precision/scores-summary.json) covers 47 scored positions across four texts. It preserves per-layer statistics and replaces the long per-expert arrays with counts of distinct experts used. Downgrading layer 46 had the largest effect (mean KL 0.25057), followed by layers 2, 4 and 6. We fixed that selection before the [held-out comparison](../../tests/mixed-precision/comparison.json) on eight other texts. The reference uses Q6_K for every expert and the original Q4_K_M shared tensors throughout.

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

All five configurations got the same seven [short answers](../../tests/qwen-answers.json) correct, truncated tasks 4 and 6 and missed task 7. This test used a Windows Ryzen 7 5800X3D, eight CPU threads, AVX2, Q8 activations, FP32 KV, batch 32, greedy direct answers and a 32-token output cap. Each configuration ran in its own process with monitoring enabled. Time per success includes failures and excludes startup and warm-up.

| Expert selection | Generated tokens | Seconds per success | Peak working set, MiB | Map open and verification, s | Weight load, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Base Q4_K | 94 | 2.110 | 17,467 | — | 14.74 |
| Selected four | 94 | 2.093 | 18,087 | 25.60 | 13.20 |
| Seed 41 | 94 | 2.046 | 18,086 | 30.65 | 13.00 |
| Seed 42 | 94 | 2.046 | 18,087 | 30.68 | 13.08 |
| All Q6_K experts | 93 | 2.382 | 24,623 | 30.66 | 10.98 |

The small timing differences among four-layer maps are inconclusive. File caching was uncontrolled. Map validation alone takes longer than answering all ten questions here, so repeated one-shot loads are expensive.

### CUDA decode

We repeated the [C# sorting prefix](archive/sustained-moe.md#reproduce) with the same saved route counts, rolling placement and a 6,144 MiB CUDA weight cap on an RTX 3080. Each process did one warm-up and one profiled run with `--monitor`. Both generated the same completion text after trimming outer whitespace. Each run matched its own warm-up for all 257 token IDs.

| Expert selection | GPU weights, MiB | Resident experts | First token, ms | Decode, tokens/s | p95 gap, ms | Last 64 steps on GPU | Sent in last 64 steps, MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Q4_K | 6,143.92 | 1,940 | 385 | 41.03 | 29.8 | 73.7% | 427 |
| Selected four | 6,142.66 | 1,868 | 418 | 38.87 | 31.5 | 72.7% | 471 |

The GPU percentages count expert assignments. With this cap the mixed run held 72 fewer experts and took 5.3% off the measured decode rate. This is one workload and one measurement per configuration. Keep the original single-file default while testing longer code tasks, a larger held-out corpus and a one-layer control for layer 46.

The [CPU fixtures](../../tests/Switchyard.Tests/ExpertMapTests.cs) compare all-base, one-layer and all-donor-expert maps against independently assembled single-file controls with the base output head. They check storage, CUDA placement previews, logits and greedy outputs. The [CUDA test](../../tests/Switchyard.Tests/CudaTests.cs) also compares a mixed map under partial residency. These controlled tests use small synthetic GGUFs.

## Forward selection results

We used the four-layer shortlist as candidates and replayed the original 47 calibration positions. The [round-by-round report](../../tests/mixed-precision/selection.json) records all ten trials. The first two promotions accounted for 95.8% of the calibration loss improvement over the base. The [two-layer map](../../tests/mixed-precision/two.json) keeps 2 and 46 at Q6_K for an additional 297 MiB. Both the two- and four-layer exports preserve their source map IDs. Header reads took 0.10–0.11 s on this host. This excludes the one-time packing pass and all weight loads.

| Layer added | Loss after addition, nats/token | Change from previous round |
| --- | ---: | ---: |
| Base | 2.54938 | — |
| 46 | 2.45768 | −0.09171 |
| 2 | 2.39110 | −0.06658 |
| 4 | 2.38842 | −0.00268 |
| 6 | 2.38412 | −0.00430 |

On the earlier 262 positions, the two-layer model scored 1.37133 nats/token compared with 1.37751 for four layers and 1.42865 for base. Those positions were already used to explore subsets. We tested a [new set of 24 tasks](../../tests/qwen-quality.json) separately. With the same eight-thread CPU settings as above and a 64-token cap, all three answered the same 17 correctly, truncated two, and spent 203 of 284 generated tokens on failures. The repetition heuristic flagged no tails. Each model ran once. The small timing differences do not establish a speed ranking.

| Target | Weight load, s | Peak working set, MiB | Seconds per success | Tokens per success |
| --- | ---: | ---: | ---: | ---: |
| Base | 16.10 | 17,606 | 2.33 | 16.7 |
| Packed two | 14.46 | 17,904 | 2.27 | 16.7 |
| Packed four | 14.65 | 18,201 | 2.43 | 16.7 |

### Q6_K decode and placement

For the [same 257-token C# run](archive/sustained-moe.md#reproduce) we kept the 6,144 MiB device weight cap, trace, Q8 activations and eight CPU threads fixed on the Ryzen 7 5800X3D and RTX 3080. Every row below uses the same two-layer GGUF. Each row summarizes three separate process launches, one profiled completion after warm-up per launch. All runs matched their own warm-up IDs and produced identical trimmed text across configurations. A separate base Q4_K check reached 41.80 tokens/s.

| Build and placement | Median decode, tokens/s | Range | Median p95 gap, ms | GPU experts | Sent in 256 steps, MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 991d2b1 rolling | 41.04 | 40.99–41.22 | 30.2 | 1,903 | 3,053 |
| Q6_K specialization, rolling | 41.38 | 40.72–41.52 | 30.0 | 1,903 | 3,053 |
| Q6_K specialization, [cost](../guides/placement.md#measured-costs) | 41.19 | 41.05–41.21 | 30.0 | 1,915 | 3,019 |

An isolated GPU check used eight Q6_K experts, 2,048 input channels, 768 hidden channels, a single Q8-rounded input and synchronized output. We swapped only the embedded PTX between builds. Median time per group fell from 232.07 to 102.94 µs. Each build ran three times, each time taking the median of 31 batches of 100 groups after four warm-up batches. Output bytes matched. Only two layers use that path in the full model. The end-to-end ranges overlap. Measured placement reduced traffic by about 1.1% versus rolling here. Both mixed precision and measured placement remain opt-in.

## Q3_K on a smaller memory budget

The [Unsloth Q3_K_S export](https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/blob/b17cb02dd882d5b6ab62fc777ad2995f19668350/Qwen3-Coder-30B-A3B-Instruct-Q3_K_S.gguf) has 337 Q3_K tensors including all 144 routed tensors, 241 F32 tensors and one Q6_K tensor. The [pinned files](methodology.md#reference-artifacts) come from different publishers and also differ in shared weights. Comparing them measures the complete exports. It cannot isolate the effect of expert precision.

We ran the [24 tasks](../../tests/qwen-quality.json) once per export on the same Windows CPU as above, with eight threads, Q8 activations, FP32 KV, greedy direct answers and a 64-token limit. Peak process memory includes runtime overhead. Total answer time includes failures and excludes warm-up and loading. File cache state was uncontrolled.

| Model | Correct | Truncated | Generated | Seconds per success | Tokens per success | Peak working set, MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M | 17/24 | 2 | 284 | 2.338 | 16.7 | 17,606 |
| Q3_K_S | 15/24 | 1 | 230 | 2.549 | 15.3 | 13,140 |
| Q3_K_S with two Q6_K layers | 15/24 | 1 | 227 | 2.594 | 15.1 | 13,617 |

Q3_K_S used 25% less peak memory and produced fewer tokens. It missed an instruction task and a code-reading task that Q4_K_M solved. On this small suite, Q4_K_M had the better time per correct answer. [Sustained GPU decode](archive/sustained-moe.md#predictive-prefetch-and-q3_k) measures a different workload.

```sh
model=models/Qwen3-Coder-30B-A3B-Instruct-Q3_K_S.gguf
switchyard bench "$model" --threads 8 --activations q8 --tasks tests/qwen-quality.json \
  --temperature 0 --effort none --max-tokens 64 --monitor --port 18086 --report q3-quality.json
```

### Two Q6_K layers on the Q3_K base

The [two-layer Q3 map](../../tests/mixed-precision/q3-two.json) uses the same Q6_K donor and layer IDs 2 and 46 chosen in the Q4 experiment. These choices have yet to be calibrated for Q3. They add 450 MiB of host weights. The Q3 base sets the unused padding ID to 151654 and the donor sets it to 151643. The active tokenizer inputs and all router weights matched. Sampling the same four blocks as above in all 768 expert matrices in those two layers gave a minimum cosine similarity of 0.9850 and mean of 0.9887. The mean for shifted expert IDs was 0.000003.

Every task had the same outcome as the Q3 base. Verifying both sources added 23.22 seconds before loading. This pair provides no evidence of a quality improvement on these tasks.

```sh
switchyard bench "$model" --expert-map tests/mixed-precision/q3-two.json \
  --threads 8 --activations q8 --tasks tests/qwen-quality.json --temperature 0 --effort none \
  --max-tokens 64 --monitor --port 18086 --report q3-two-quality.json
```
