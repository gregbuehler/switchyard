# Expert residency, speculative lookup and CUDA prefill

These experiments ask three different questions. Can we reduce CPU expert work for the same router choices? Can we commit more than one token per pass without changing greedy output? How much of a faster CUDA kernel reaches the user?

The CUDA measurements used a Ryzen 7 5800X3D and RTX 3080 on Windows. The CPU lookup measurements used an M1 Pro on macOS. All builds used .NET 10 Release, packed weights, Q8 activations and FP32 KV. The two experimental CLI options are off by default. The CUDA kernel changes apply automatically.

## Expert residency

[Smoothed placement](../guides/placement.md#rolling-placement-for-long-responses) keeps the existing within-layer slots, five-hit margin and transfer limits. It refreshes twice as often as rolling and retains fractional scores. We evaluated a range of decay rates, score margins and refresh intervals on these same workloads. Treat the following as development measurements.

A temporary diagnostic recorded the selected expert IDs from a rolling run of Qwen3-Coder 30B A3B Q4_K_M. We replayed the 851,328 decode assignments in their original order, starting with the same 1,889 slots. We applied each policy's replacements **after** scoring each token. Placement carried from presentation to poker, while scores reset. The replay exactly reproduced rolling's live hit and replacement counts. Files saved by `--save-routes` contain aggregate counts and cannot reproduce this ordered replay.

| Metric | Rolling | Smoothed |
| --- | ---: | ---: |
| Presentation GPU coverage | 78.76% | 83.21% |
| Poker GPU coverage | 70.90% | 72.83% |
| CPU assignments | 229,699 | 207,507 |
| Expert uploads | 8,593 | 7,404 |

That is **9.7% fewer CPU assignments and 13.8% fewer uploads**. Counting 2.53125 MiB of packed weights per CPU assignment or upload gives 589 versus 531 GiB of logical reads. Actual DRAM traffic depends on cache reuse and staging. The replay excludes transfer latency.

In live generation the CPU and GPU may round differently. With the same intermediate CUDA build, switching from rolling to smoothed changed **both answers**. The presentation went from 599 to 575 tokens and poker from 1,620 to 2,099. Combined wall time went from 113.62 to 126.85 seconds. We did not score the changed answers. Keep rolling for comparisons that need the original placement sequence.

## Speculative lookup

[History lookup](../guides/cli.md#compare-greedy-decoding-with-a-draft) proposes up to three tokens here. The adaptive variant backs off separately for short, medium and long suffixes when verification costs more than the tokens it commits. In `bench`, both modes compare against ordinary greedy decoding. Each measured pair matched **all token IDs and the finish reason**.

Times are medians including prompt processing, excluding load. Each process warmed both paths and alternated their order. Each row has its own greedy control. Speedup is the ratio of the two medians.

| Workload | Mode | Accepted / proposed | Greedy | Lookup | Speedup |
| --- | --- | ---: | ---: | ---: | ---: |
| Repeated text, M1 Pro | Fixed | 191 / 191 | 2,459 ms | 970 ms | 2.53× |
| Repeated text, M1 Pro | Adaptive | 191 / 191 | 2,483 ms | 962 ms | 2.58× |
| Memory allocation question, M1 Pro | Fixed | 148 / 178 | 2,296 ms | 1,383 ms | 1.66× |
| Memory allocation question, M1 Pro | Adaptive | 143 / 169 | 2,393 ms | 1,315 ms | 1.82× |
| Code, M1 Pro with Granite | Fixed | 166 / 217 | 4,396 ms | 4,279 ms | 1.03× |
| Code, M1 Pro with Granite | Adaptive | 150 / 177 and 159 / 195 | 4,464 ms | 4,316 ms | 1.03× |
| Code, Ryzen + CUDA | Fixed | 15 / 42 | 9,699 ms | 10,212 ms | 0.95× |
| Code, Ryzen + CUDA | Adaptive | 12 / 27 | 9,763 ms | 9,957 ms | 0.98× |

For the first four rows the M1 Pro ran [Qwen3-0.6B Q8_0](methodology.md#reference-artifacts) with four workers, 256 output tokens and three timed runs per mode. Use each of the [two lookup prompts](cuda-experts.md#can-a-repeated-suffix-replace-a-draft-model) as `$prompt` below. The repeated sentence deliberately favors lookup. Adaptive lookup skipped eight matches on the memory question. Its decisions depend on timing.

```sh
for mode in --lookup --adaptive-lookup
do
  switchyard bench models/Qwen3-0.6B-Q8_0.gguf "$prompt" "$mode" \
    --threads 4 --activations q8 --temperature 0 --max-tokens 256 --runs 3
done
```

For both code tests we used the [same raw prompt](cuda-graphs.md#reproduce-the-short-prompt). The M1 Pro used [Granite 3.1 1B-A400M Instruct Q4_K_M](../architecture/granite.md) with the CPU command above, changing the model, output limit to 512 and run count to two. The adaptive controller skipped 30 matches in one run and 14 in the other.

The desktop ran Qwen3-Coder 30B A3B Q4_K_M with fixed frequency placement and the same CUDA settings as the 4K test below. These two-run measurements used the first batched CUDA build, before specializing consecutive addresses in full tiles. Each adaptive run skipped eight matches. Nine proposal rounds still cost about 573 ms, or 64 ms per round. Ordinary steps averaged 18 ms. **Greedy won on this workload.** Sharing weights among drafted positions helps less when the positions route to different experts.

```sh
for mode in --lookup --adaptive-lookup
do
  switchyard bench "$model" "$prompt" "$mode" --draft-tokens 3 \
    --threads 8 --batch-size 128 --activations q8 --max-tokens 512 --runs 2 \
    --cuda-mib 7168 --cuda-kv 6144 --cuda-graphs \
    --cuda-placement frequency --cuda-routes "$routes"
done
```

## CUDA prefill

The [CUDA kernels](../../src/Switchyard/Cuda/Projection.cu) unpack Q4_K and Q6_K weights once for up to four positions. Consecutive projections use direct addresses on complete tiles. Grouped experts use routed positions for gate and up and assigned slots for down. The previous build already specialized complete Q6_K projection tiles.

We compared the embedded PTX from the [packed CPU projection build](packed-projections.md) against the new PTX on the same GPU. A local probe alternated the two modules in A/B/B/A order with identical, seeded [test matrices](../../tests/Switchyard.Tests/CudaProbe.cs). The table reports ratios of median CUDA event times from two independent repetitions. All output buffer hashes matched.

| 128 positions | Q4_K speedup | Q6_K speedup |
| --- | ---: | ---: |
| 2,048 × 2,048 projection | 2.87× both times | 1.04× both times |
| 32 expert tiles | 2.25–2.26× | 1.85–1.88× |
| 128 expert tiles | 2.48–2.61× | 2.02–2.05× |

Each median uses ten samples after warm-up. Projection times average 50 launches per sample with inputs already on the device. Expert tests use 32 matrix groups, 2,048 input channels, 768 hidden channels and four assignments per tile. They include input transfer, activation rounding, gate, up, activation, down and return of individual contributions. The 128-tile case cycles through the same 32 groups four times. These probes isolate GPU work. They exclude routing, CPU experts, model loading, attention and sampling.

### End-to-end comparison

We repeated the [4K rolling protocol](packed-projections.md#qwen3-coder-on-ryzen-and-cuda) with the same seed trace. Each fresh service received the presentation first and poker second. Both used eight workers, 128-position batches, CUDA graphs, 7,168 MiB for weights and KV, 6,144 GPU KV positions, greedy decoding and no prompt cache. Times exclude model loading. The earlier build's captures serve as the baseline.

| Qwen3-Coder 30B A3B | Prompt tokens | Output tokens | First text, baseline → final | Total, baseline → final |
| --- | ---: | ---: | ---: | ---: |
| Q4_K_M presentation | 4,117 | 599 | 41.25 → 46.56 s | 52.82 → 58.22 s |
| Q4_K_M poker | 4,102 | 1,620 | 28.93 → 30.71 s | 62.61 → 65.44 s |
| Q6_K presentation | 4,117 | 622 | 34.14 → 35.63 s | 48.23 → 49.89 s |
| Q6_K poker | 4,102 | 1,981 | 25.59 → 25.55 s | 76.62 → 76.53 s |

All four visible answers matched byte for byte, with the same prompt hashes, token counts and stop reasons. The two Q4_K_M requests used 1,889 resident experts, 1,688,082 GPU assignments, 2,324,718 CPU assignments and 8,593 swaps in both builds. Q6_K used 1,368 resident experts, 1,450,291 GPU assignments, 2,709,965 CPU assignments and 10,493 swaps in both builds.

The table shows the first run of each export on the final build. We ran the Q4_K_M baseline and final binary again to check timing variation.

| Q4_K_M captures in time order | Presentation first text | Poker first text | Combined total |
| --- | ---: | ---: | ---: |
| Earlier baseline | 41.25 s | 28.93 s | 115.43 s |
| Final build | 46.56 s | 30.71 s | 123.66 s |
| Baseline rerun | 43.35 s | 29.97 s | 119.25 s |
| Final build rerun | 41.83 s | 28.50 s | 115.61 s |

All rerun answers and assignment counts matched. The variation between runs of the same build exceeded the difference between builds. Q6_K took **126.42 seconds** against 124.84 seconds. The intermediate CUDA build took 113.62 seconds on Q4_K_M and 125.11 on Q6_K. The first Q6_K request on the final build overlapped a model file transfer to the host. The mixed CPU and GPU runs do not establish an end-to-end speedup. Faster GPU work can be hidden behind CPU expert evaluation.

### All experts resident

We isolated the case where CUDA handles every routed expert with [Granite 3.1 1B-A400M Instruct Q4_K_M](../architecture/granite.md). A 2,048 MiB CUDA cap held all 768 experts. We kept 128-position batches, eight CPU workers, CUDA graphs and FP32 KV. Granite uses host attention and KV. The two packets produced 4,724 and 4,350 prompt tokens with this tokenizer. Each service recorded 1,947,840 GPU expert assignments and zero CPU assignments.

This test measures prefill and a fixed **512-token prefix**. Every response reached the generation cap and the presentation exceeded the 4K target by more than 10%. The [long-form comparison](../../tests/longform/compare.py) excludes these captures. We checked the visible prefix bytes, prompt hashes and token counts separately. These measurements say nothing about the quality or length of completed answers.

Each cell sums the two requests. Both pairs produced identical visible prefixes for both tasks. We used a fresh process for each build in each pair, without a prompt cache.

| Order | First text, baseline → final | Through 512 tokens, baseline → final |
| --- | ---: | ---: |
| Baseline first | 32.94 → 27.69 s | 53.08 → 47.27 s |
| Final first | 31.00 → 27.04 s | 50.13 → 46.78 s |

Across these four requests per build, time to first text fell **14.4%** and time through the prefix fell **8.9%**. Nearly all savings came before the first visible text.

Start a fresh service for each capture and run the client from another terminal. Give each capture a separate output directory.

```sh
switchyard serve models/granite-3.1-1b-a400m-instruct-Q4_K_M.gguf \
  --model-id bench --port 19147 --monitor --prompt-cache 0 \
  --threads 8 --batch-size 128 --activations q8 --kv-cache f32 \
  --cuda-mib 2048 --cuda-graphs
```

```sh
python3 tests/longform/run.py --engine granite --model bench --port 19147 \
  --out TestResults/granite-prefill --sizes 4096 --max-tokens 512 --tasks deck poker
```
