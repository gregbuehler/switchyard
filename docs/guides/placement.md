# CUDA expert placement

When only part of an MoE model fits on the GPU, the router still selects the same number of experts. Switchyard runs the resident experts on CUDA and the remaining selections on CPU. Placement decides which complete gate, up and down groups to keep on the device. The CPU retains the router and a full copy of the model. Attention uses host KV by default. A [device KV mirror](cuda.md#device-attention) reduces the budget available for experts. See [CUDA execution](cuda.md) for hardware requirements and kernel details.

Precision determines the stored weights and the size of each slot. Residency determines which device evaluates an expert. An optional [expert map](mixed-precision.md) selects encodings before placement and keeps them fixed across exchanges.

## Measured costs

`--cuda-placement cost` combines a route trace with CPU and GPU timings for each combination of gate, up and down formats. Generate the trace on an independent workload. Choose a GPU weight cap that holds the shared projections and leaves some experts from each format on each processor. An automatic budget can put every expert on one side. Use the same CPU and CUDA settings at calibration and inference.

```sh
model=mixed.gguf
switchyard bench "$model" --threads 8 --activations q8 --cuda-mib 6144 --measure-costs costs.json
switchyard bench "$model" "Write an iterator in C#" --threads 8 --activations q8 \
  --runs 1 --max-tokens 64 --save-routes routes.json
switchyard plan "$model" --threads 8 --activations q8 --cuda-mib 6144 \
  --cuda-placement cost --cuda-costs costs.json --cuda-routes routes.json
switchyard serve "$model" --threads 8 --activations q8 --cuda-mib 6144 \
  --cuda-placement cost --cuda-costs costs.json --cuda-routes routes.json --monitor
```

The [timing pass](../../src/Switchyard/Cuda/ExpertCosts.cs) chooses one representative layer per format with at least top-k CPU experts and top-k GPU experts. It times forced, single-token routes on each side, including scheduling and reduction. Ten warm-ups precede 31 paired samples. It writes median group times in microseconds. Recalibrate after changing the hardware, runtime or kernels. The loader checks router digest, top-k, CPU settings, format coverage and device ordinal. Live CUDA also checks the device name.

The [planner](../../src/Switchyard/Cuda/CudaPlacementPlanner.cs) estimates nonnegative time saved per assignment from the median CPU minus GPU time divided by top-k. It first reserves up to top-k slots per layer in rank order, capacity permitting. It prioritizes the remaining slots by observed frequency times predicted savings per aligned byte. Rolling swaps stay within a layer and sort by recent hit gain times that same savings per byte. Mixed CPU/GPU work can overlap, so the estimated savings are a ranking heuristic. Compare real response time and transfer volume with seeded rolling at the same cap.

## Compare placements on a CPU

Pick a supported MoE GGUF and two disjoint sets of [tasks](cli.md#answer-benchmarks). Use one set to choose experts and reserve the other to test that choice. Match the intended workload's prompt lengths, output limit, sampling, activation precision and [prompt cache](prompt-cache.md). These examples use a sample weight budget of 4096 MiB. Choose a cap that leaves room for some experts after shared projections.

```sh
switchyard bench coder.gguf --tasks train.json --effort none --save-routes train.routes.json
switchyard bench coder.gguf --tasks test.json  --effort none --save-routes test.routes.json

switchyard plan coder.gguf --cuda-mib 4096 --eval-routes test.routes.json
switchyard plan coder.gguf --cuda-mib 4096 --cuda-placement contiguous --eval-routes test.routes.json
switchyard plan coder.gguf --cuda-mib 4096 --cuda-placement frequency --cuda-routes train.routes.json --eval-routes test.routes.json
switchyard plan coder.gguf --cuda-mib 4096 --cuda-placement balanced --cuda-routes train.routes.json --eval-routes test.routes.json
```

These commands need no CUDA driver. Raw benchmarks can collect counts too, for example `switchyard bench coder.gguf "Write a binary search in C#" --runs 1 --max-tokens 128 --save-routes sample.json`. Add `--cuda` to a benchmark to collect counts using the hybrid engine.

The preview spends the weight cap on the output projection first, then projection groups in model order, then experts. Each matrix is aligned to 256 bytes. Groups too large for the remaining budget stay on CPU. The preview uses GGUF metadata and the selected weight format. Reading a trace also reads the router matrices for compatibility. Workspace, driver and free-memory constraints can reduce the actual weight budget at load time.

`Resident` reports expert counts in active layer order. `Calibration` and `Held out` report the share of assignments that would hit a resident expert in each trace. For example, if 300 out of 1,000 held-out selections hit, coverage is 30%. This estimates work distribution. It cannot predict token rate, synchronization costs, or changes to routing caused by numerical differences. To verify performance, measure held-out requests on the target hardware.

## Choose a policy

Use `--cuda-placement MODE` with local `run`, `serve`, `bench` or `plan`. This flag enables CUDA. For a remote client, configure placement on the server.

| Mode | Calibration via `--cuda-routes FILE` | Initial order |
| --- | --- | --- |
| `round-robin` (default) | Omit | Expert 0 from every layer, then expert 1 from every layer, and so on. |
| `contiguous` | Omit | All experts from the first active layer, then the next, in ascending expert ID order. |
| `frequency` | Required | Highest observed selections per aligned byte first, across all layers. |
| `balanced` | Required | The most selected expert from each layer, then the second most selected, and so on. Within a round, higher selections per aligned byte go first. |
| `adaptive` | Optional | Start with frequency when seeded, otherwise round-robin. Update between requests. |
| `rolling` | Optional | Start with balanced when seeded, otherwise round-robin. Update during decode. |
| `smoothed` | Optional | Start like rolling. Update more often and retain fractional demand scores. |
| `prefetch` | Optional | Same seed as rolling. Predict next-token demand and copy asynchronously. |
| `cost` | Required | Use the trace with [measured costs](#measured-costs) for each layer. |

The calibrated policies break ties by expert ID, then layer order. Frequency uses a greedy ordering. Different matrix sizes can leave unused space. Balanced spreads slots across layers but may put work on both devices in more layers. Contiguous can reduce mixed layers even with lower assignment coverage.

Adaptive placement keeps a per-layer distribution of observed selections. A completed request contributes half the next score and the existing history contributes half, independent of request length. Without a seed the first observation sets the distribution. At a request boundary, at most 32 higher-scoring experts can replace colder residents of equal total aligned size. Cancelled requests and complete cache hits with no fresh routing leave placement unchanged. Warm-up requests can affect subsequent placement. A plan previews only the initial allocation. Adaptive history lasts for the loaded model's lifetime and can reflect requests from different clients.

## Rolling placement for long responses

[Rolling placement](../../src/Switchyard/Cuda/RollingRouting.cs) tracks which experts the router selects **during this response**. It preserves the router's top-k and the weight budget. CPU and GPU reductions can round differently, so a change of placement may change the generated text.

- Start tracking when the first token has been sampled and at least 32 tokens remain in the generation budget. Prompt evaluation, cached prompt positions and the raw benchmark warm-up contribute no scores.
- Every 16 decode steps, compare the most selected CPU experts with the least selected residents in the same layer. Require a score advantage of at least five. Halve scores after ranking, rounding down.
- Apply the largest gains first, reusing equal-sized slots. Move up to eight experts per step with a 24 MiB upload target. A larger expert can move alone. Discard pending candidates when the next ranking is ready. Stop moving weights when fewer than 16 tokens remain or generation ends.

Use `--cuda-placement smoothed` to rank every **eight** steps and retain **7/8** of each score. Scores use eight fractional bits. A one-off selection can still contribute at the next refresh. The five-hit margin, 32-token minimum, 16-token cutoff, transfer budget and within-layer exchange rules stay the same. This is an experiment for recurring demand. In the [4K replay](../benchmarks/residency-and-lookup.md#expert-residency), it reduced CPU assignments and uploads. Live answers changed.

Scores expire with the request. Replacements already made persist for the loaded model, including after cancellation. A later request may inherit the previous client's placement. A plan shows only the initial allocation. Use a fresh process and `--runs 1` to measure the first response. Multiple runs in one process also measure the effect of reuse.

A [background worker](cuda.md#small-inputs-and-expert-uploads) can stage weights and start uploads during the next token. Only work that needs the new expert waits for it at first use. Rolling, smoothed and cost placement keep every scheduled exchange even when the copy stream is busy. Transfers can cost more than they save when demand shifts quickly. Compare [sustained decode](../benchmarks/archive/sustained-moe.md) against a static policy on representative prompts.

## Predictive prefetch

Use `--cuda-placement prefetch` to try [next-token prediction](../../src/Switchyard/Cuda/PredictiveRouting.cs). It uses the same start and stop limits as rolling. During decode, each expert has a 32-bit selection history. Repeated passes through a looped layer count once, using the first pass. The actual router still selects every expert. The CPU handles selections outside GPU memory.

A forecast requires a selection on the current step and at least two of the preceding three steps. The candidate must have at least four more selections in the last 32 steps than a resident with no selections in the last four. Each layer offers its best pair. The highest gains get priority, with a hard limit of eight uploads and 24 MiB total per token. Oversized experts stay on their current device.

[Transfers](cuda.md#small-inputs-and-expert-uploads) start after a token finishes. They reuse slots within the same layer and overlap with work on the next token. Predictions expire at the request boundary. Completed exchanges persist, even after cancellation. A busy copy stream skips the batch. No speculative transfer is required for correctness.

The `Prefetch` line in `bench` and `top` reports the number of uploaded experts selected on the next decode step out of the predictions evaluated. A cancelled request can leave uploads without a next step. The byte counter includes alignment padding and excludes activation transfers. Compare [wall time and output quality](../benchmarks/archive/sustained-moe.md#predictive-prefetch-and-q3_k) as well as prediction accuracy.

## Validate on the target device

```sh
switchyard bench coder.gguf --tasks test.json --effort none --cuda-mib 4096 --report baseline.json
switchyard bench coder.gguf --tasks test.json --effort none --cuda-mib 4096 --cuda-placement frequency --cuda-routes train.routes.json --report calibrated.json
switchyard bench coder.gguf --tasks test.json --effort none --cuda-mib 4096 --cuda-placement adaptive --cuda-routes train.routes.json --profile --report profile.json
switchyard serve coder.gguf --cuda-mib 4096 --cuda-placement frequency --cuda-routes train.routes.json
```

Compare success rate, time per successful answer, first-answer latency, and token counts alongside actual GPU and CPU assignments. Use separate `--profile` runs for CUDA timing, including warm-up. Task reports include the placement mode and, when requested, a timing summary. Try `--cuda-graphs` separately to replay eligible fixed single-token projection groups. Profiling and calibration add overhead. Keep them off when comparing ordinary service latency.

## Trace files

`bench --save-routes FILE` creates a new JSON file after a successful run. It counts measured prefill and decode assignments, excluding warm-up and positions restored from the prompt cache. Task runs pool all evaluated modes and turns. Use `--effort` to isolate one mode. A run that evaluates no fresh positions cannot calibrate a placement. Disable prompt caching or evaluate more tokens in that case. Draft verification and layer loops are unsupported for traces.

Version 1 records active GGUF layer IDs, expert count, top-k, a SHA-256 router fingerprint, and a row of integer counts per layer in expert ID order. The fingerprint covers architecture, relevant dimensions, active layers, and decoded router weights. It permits equivalent routers across weight encodings. Check the model artifact separately if exact identity matters. The loader rejects incompatible layouts, fingerprints, malformed counts, and incomplete layers.

Files omit prompts, generated text, token IDs, model paths, per-token order and router logits. Counts can still reflect workload patterns. Treat traces as workload data. The normal raw benchmark console output includes a sample completion.
