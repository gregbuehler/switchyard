# CUDA expert placement

When only part of an MoE model fits on the GPU, the router still selects the same number of experts. Switchyard runs the resident experts on CUDA and the remaining selections on CPU. Placement decides which complete gate, up and down groups to keep on the device. It leaves the router, attention over KV, and a full copy of the model in host memory. See [CUDA execution](cuda.md) for hardware requirements and kernel details.

Precision determines the stored weights and the size of each slot. Residency determines which device evaluates an expert. The [mixed-precision proposal](mixed-precision.md) would select encodings before placement and keep them fixed across exchanges.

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

The calibrated policies break ties by expert ID, then layer order. Frequency uses a greedy ordering. Different matrix sizes can leave unused space. Balanced spreads slots across layers but may put work on both devices in more layers. Contiguous can reduce mixed layers even with lower assignment coverage.

Adaptive placement keeps a per-layer distribution of observed selections. A completed request contributes half the next score and the existing history contributes half, independent of request length. Without a seed the first observation sets the distribution. At a request boundary, at most 32 higher-scoring experts can replace colder residents of equal total aligned size. Cancelled requests and complete cache hits with no fresh routing leave placement unchanged. Warm-up requests can affect subsequent placement. A plan previews only the initial allocation. Adaptive history lasts for the loaded model's lifetime and can reflect requests from different clients.

## Rolling placement for long responses

[Rolling placement](../src/Switchyard/Cuda/RollingRouting.cs) tracks which experts the router selects **during this response**. It preserves the router's top-k and the weight budget. CPU and GPU reductions can round differently, so a change of placement may change the generated text.

- Start tracking when the first token has been sampled and at least 32 tokens remain in the generation budget. Prompt evaluation, cached prompt positions and the raw benchmark warm-up contribute no scores.
- Every 16 decode steps, compare the most selected CPU experts with the least selected residents in the same layer. Require a score advantage of at least five. Halve scores after ranking, rounding down.
- Apply the largest gains first, reusing equal-sized slots. Move up to eight experts per step with a 24 MiB upload target. A larger expert can move alone. Discard pending candidates when the next ranking is ready. Stop moving weights when fewer than 16 tokens remain or generation ends.

Scores expire with the request. Replacements already made persist for the loaded model, including after cancellation. A later request may inherit the previous client's placement. A plan shows only the initial allocation. Use a fresh process and `--runs 1` to measure the first response. Multiple runs in one process also measure the effect of reuse.

Transfers can cost more than they save when demand shifts quickly. Compare [sustained decode](sustained-moe.md) against a static policy on representative prompts.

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
