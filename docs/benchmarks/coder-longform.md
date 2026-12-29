# Coder 30B with long prompts

## CUDA with a 4K prompt

The two [long-form requests](longform.md) finished in **133.2 seconds** on the RTX 3080 and Ryzen 7 5800X3D. That saves 12.4 seconds (8.5%) over the previous build and 179.1 seconds (57.4%) over the original baseline. Each build ran each request once. All twelve streams stopped normally. Each task’s answer matched byte for byte across builds, including any mistakes. See the [timings and hashes](coder-cuda.csv).

| Request | Build | Input tokens | Output tokens | First text | After first text, tokens/s | Total |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Presentation | Baseline | 4,117 | 622 | 86.88 s | 17.33 | 122.72 s |
| Presentation | First optimization | 4,117 | 622 | 58.59 s | 23.72 | 84.77 s |
| Presentation | Split attention | 4,117 | 622 | 51.26 s | 26.92 | 74.33 s |
| Presentation | Pipelined | 4,117 | 622 | 48.05 s | 34.13 | 66.24 s |
| Presentation | Paired | 4,117 | 622 | 36.32 s | 35.50 | 53.81 s |
| Presentation | Read-ahead | 4,117 | 622 | 33.49 s | 39.23 | 49.32 s |
| Poker CLI | Baseline | 4,102 | 1,981 | 58.92 s | 15.15 | 189.58 s |
| Poker CLI | First optimization | 4,102 | 1,981 | 42.96 s | 20.32 | 140.39 s |
| Poker CLI | Split attention | 4,102 | 1,981 | 39.40 s | 23.15 | 124.92 s |
| Poker CLI | Pipelined | 4,102 | 1,981 | 35.93 s | 29.96 | 102.02 s |
| Poker CLI | Paired | 4,102 | 1,981 | 27.70 s | 30.92 | 91.73 s |
| Poker CLI | Read-ahead | 4,102 | 1,981 | 25.69 s | 34.04 | 83.85 s |

Compared with the paired build, combined time to first text fell 7.6%, from 64.02 to 59.18 seconds. The remaining generation time fell 9.2%, from 81.52 to 73.99 seconds. Pooled throughput after first text rose from 31.91 to 35.15 tokens/s. The rate estimates divide output tokens after the first by elapsed time from the first nonempty text to the final stream marker.

All six builds used the same placement budget and reported identical data transfer and routing totals. With startup included, each recorded 1,450,291 GPU and 2,709,965 CPU expert assignments, 10,493 expert replacements and 520,032 token/layer pairs in GPU attention. Splitting attention adds a kernel launch per eligible token at each layer.

### Host expert read-ahead and four-input Q6_K

Cold expert weights put this CPU close to its memory bandwidth limit. Eight workers took 95.55 µs to read one vector per cache line across three 768 × 2,048 Q6_K matrices and 96.46 µs to multiply the matrices by an input. Reusing the same three matrices brought those times to 9.94 and 53.13 µs. The cold test cycled through 512 matrices. Each value is the median of nine samples of 240 groups after warm-up.

[Host read-ahead](../../src/Switchyard/Cpu/ExpertReadAhead.cs) uses the residual before attention to estimate the top experts. Once CUDA has its input, CPU workers can issue cache hints for up to four predicted host experts. On this model that covers at most 14.77 MiB of weights per layer. The real router still runs after attention. In a rotating trial, 13,737 of 16,932 guesses (81.1%) were selected for CPU execution.

| Actual CPU experts in the layer | No hints | Hints every 64 bytes | Hints every 32 bytes |
| ---: | ---: | ---: | ---: |
| 1 | 410.7 µs | 368.0 µs | 361.6 µs |
| 2 | 502.6 µs | 449.0 µs | 443.4 µs |
| 4 | 688.7 µs | 625.3 µs | 611.5 µs |
| 6 | 893.9 µs | 817.9 µs | 807.4 µs |

These are median times from attention submission through expert evaluation, including the prediction. Each policy ran for 128 of 768 measured steps with different tokens. Grouping layers by their actual CPU expert count reduces one source of variation. Both read-ahead trials matched the earlier 829-token run on IDs and hashes of logits and routes. The retained 32-byte stride issues two hints per 64-byte cache line. It can increase memory traffic on misses.

For prefill, the [AVX2 kernel](../../src/Switchyard/Cpu/KQuantAvx.cs) unpacks half a Q6_K block and computes all four integer dot products before unpacking the other half. This reduces the number of weight vectors needed at once. With four inputs, time per input fell from 42.85 to 38.19 µs for 2,048 columns and 768 rows, and from 42.85 to 38.46 µs with the dimensions exchanged. These are single-thread medians of 13 alternating samples of 70 products. Both implementations matched scalar output for one, two and four inputs. The HTTP results combine the prefill and decode changes.

### Paired prefill and CPU scheduling

The [paired prefill loop](../../src/Switchyard/Cuda/CudaPrefill.cs) alternates two consecutive batches, layer by layer. While CPU workers evaluate the first batch’s experts, the GPU can run attention for the second batch at that layer. During the second batch’s CPU work, the GPU can start the first batch’s next layer. This requires a second set of host activations. The existing stream, CUDA scratch space, KV reservation and expert placement stay the same.

On the fresh poker check below, pairing alone cut first-token time from 43.14 to 33.67 seconds. The [two-layer regression test](../../tests/Switchyard.Tests/CudaTests.cs) compares four full batches and a three-token tail with serial cache extensions. At 32 positions per batch, the number of separate attention waits fell from ten to four. With eight positions and one resident expert per layer, the pinned buffer was 48 floats short and the engine kept all ten waits.

For single-token decode, [AVX2 workers](../../src/Switchyard/Cpu/CpuExperts.cs) can claim smaller groups of expert rows. Two instrumented runs rotated policies over 768 steps each, after 60 warm-up steps and the first sample. Each policy covered 128 steps per run, with different tokens and active experts. The two runs produced the same 829 token IDs and identical digests of all logits and routes.

| CPU experts in the layer | Fixed split | 16 jobs per worker | 32 jobs per worker | 64 jobs per worker |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 115.0 µs | 108.1 µs | 113.6 µs | 138.9 µs |
| 3 | 312.7 µs | 294.8 µs | 295.3 µs | 302.8 µs |
| 6 | 615.1 µs | 594.9 µs | 589.0 µs | 589.3 µs |

These are median CPU expert times from the second run. The job counts are targets across all CPU experts in a layer, rounded up to equal stripe counts per expert. The retained policy targets 32 jobs per worker with at least 12,288 weights per stripe on average. On this model, one CPU expert gets 16 jobs per worker and two get 32. The full HTTP comparison measures that combined policy with paired prefill.

### Pipelined attention and expert uploads

[Attention](../../src/Switchyard/Cuda/Projection.cu) starts loading a full tile of 128 values per thread before calculating softmax. The running sum still rounds after rescaling, then performs the same sequence of fused multiply-adds. A version that allowed the compiler to change this rounding failed the byte comparison and was discarded. The retained version matched on 35 combinations of prefix length and KV head count.

| CUDA work | Split attention build | Pipelined build |
| --- | ---: | ---: |
| One query, 4,096 previous positions | 256.5 µs | 113.0 µs |
| One query, 5,503 previous positions | 376.5 µs | 134.8 µs |
| One query, 16,383 previous positions | 1,001.3 µs | 410.9 µs |
| Q6_K projection, 128 inputs, 2,048 columns, 4,096 rows | 1,912.3 µs | 916.8 µs |
| Q6_K projection, 128 inputs, 4,096 columns, 2,048 rows | 1,785.8 µs | 1,065.9 µs |

These are medians of five CUDA event intervals per implementation. Each interval covered 36 attention calls with 32 query heads and four KV heads or 12 projection calls. The projection kernel unpacks each Q6_K weight once for four inputs and unrolls the eight groups in each block. All six projection cases matched the previous FP32 bytes, including a 37-input batch with one token left over.

The [CPU batch loop](../../src/Switchyard/Cpu/CpuMatVec.cs) reuses Q6_K bias corrections across up to 256 KiB of weights on AVX2 with Q8 activations. The previous target was 32 KiB. For four inputs sharing a 768-row, 2,048-column matrix, a single thread took 41.27 µs per input, down from 43.39 µs. These are medians of nine samples with rotating tile sizes.

[Rolling placement](../guides/placement.md#rolling-placement-for-long-responses) stages all three projections for an expert in one asynchronous upload. Swapping six experts totaling 22.15 MiB took 2.01 ms, down from 2.96 ms, when the compute stream immediately waited for all six. CPU submission alone fell from 2.88 to 1.50 ms. These are medians of 59 alternating trials per path. During generation, work on other layers can proceed until a new expert is needed. The queue uses up to 24 MiB of additional pinned host memory.

### Split attention and Q6_K bias correction

For one query on a long prefix, [CUDA attention](../../src/Switchyard/Cuda/CudaAttention.cs) scores independent tiles concurrently. A second kernel visits the scores in order. It keeps the same FP32 running softmax and adds each weighted value in the same order. The tiles use spare projection workspace. Batches, short histories, insufficient space and head widths other than 128 keep the fused path.

On 32 query heads and four KV heads, a 4,096-token prefix took 282 µs per layer with two kernels and 390 µs with one. With only 128 tokens, splitting cost 19 µs versus 13 µs fused. The dispatcher requires at least 512 prior positions. These are medians of five CUDA event intervals with 36 calls to each implementation per interval. The kernels returned identical FP32 bytes on 50 combinations of prefix length and KV head count. The [workspace boundary test](../../tests/Switchyard.Tests/CudaTests.cs) compares results when score storage fits exactly and when it falls short by one float.

The [AVX2 Q6_K loop](../../src/Switchyard/Cpu/KQuantAvx.cs) reuses each input’s bias correction across output rows. It sums four products in 16 bits before widening, then applies the correction independently to each 16-code group. The stack buffer uses at most 2 KiB per input. Wider matrices retain the original per-pair correction. The [scalar cross-check](../../tests/Switchyard.Tests/KQuantTests.cs) covers extreme codes and widths on both sides of the limit.

| Inputs sharing a matrix | Previous µs per input | With bias correction reused, µs per input |
| ---: | ---: | ---: |
| 1 | 84.22 | 70.55 |
| 2 | 79.83 | 56.85 |
| 4 | 55.11 | 42.16 |

These single-thread timings include preparation. The 768-row matrix had 2,048 columns. Each figure is the median of 11 timed samples of 64 products in rotating implementation order after warm-up. The full-model profile below shows that sustained expert time changed little. The isolated CPU gains were most useful during prompt processing.

### First optimization

- [CUDA attention](../../src/Switchyard/Cuda/Projection.cu) specializes 128-wide heads and issues more independent value loads while keeping the order of the sum. With 32 query heads, four KV heads and a 4,096-token prefix, one layer took 360 µs per decoding step, down from 569 µs. A batch of 128 at that prefix took 7.09 ms, down from 7.67 ms. The initial batch of 128 with an empty prefix regressed from 107 to 113 µs. These are medians of five CUDA event timings. Output values matched at all 12 tested shapes across widths 64, 96, 128 and 256.
- Single-token Q4_K and Q6_K projections now use the same specialized dot products as expert tiles. Q8_0 expert tiles also use the specialized path. [CUDA tests](../../tests/Switchyard.Tests/CudaTests.cs) compare single-token results with batched execution and graph replay.
- The [AVX2 kernel](../../src/Switchyard/Cpu/KQuantAvx.cs) passes a constant format to the four-input Q6_K loop so the JIT can remove unused unpacking branches. For a 768-row matrix with 2,048 columns, a single thread took 55.6 µs per input, down from 70.3 µs. Both matched the scalar output. This was the median of nine alternating measurements after warm-up.

These isolated measurements help explain the changes. The first optimization combined all three changes in the service comparison.

### Numerical check on a fresh process

We also ran poker alone, starting a fresh process per build. The order was first optimization, baseline, split attention, pipelined, paired, then read-ahead. For each build a local probe rendered the same 4,102-token prompt, ran 128 greedy steps and captured each token ID. It hashed the full FP32 logit vectors and the ordered expert IDs and FP32 routing weights during prefill and generation. All 128 token IDs matched. The SHA-256 digests matched across 19,447,808 logits and 1,623,936 expert selections with their weights.

| In-process measurement | Baseline | First optimization | Split attention | Pipelined | Paired | Read-ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First token | 68.25 s | 57.02 s | 44.96 s | 43.14 s | 33.20 s | 30.26 s |
| Total through token 128 | 76.92 s | 63.94 s | 51.20 s | 48.47 s | 38.27 s | 34.87 s |
| Attention and projections per step, steps 65–127 after first token | 33.95 ms | 21.56 ms | 16.55 ms | 10.33 ms | 10.30 ms | 10.40 ms |
| Expert work per step, same window | 26.79 ms | 26.39 ms | 26.08 ms | 25.92 ms | 24.19 ms | 20.57 ms |
| Vocabulary projection per step, same window | 2.07 ms | 0.64 ms | 0.64 ms | 0.67 ms | 0.65 ms | 0.65 ms |

An earlier trial with the same kernels and a different dispatch for wide CPU inputs took 53.27 s and matched the same digests. These checks used the initial placement and included instrumentation. Keep their timings separate from those of the complete HTTP streams. In the final window, read-ahead reduced expert time from 24.19 to 20.57 ms per step. Attention and projection time includes the preliminary CPU ranking and cache hints.

As a separate check, the final build matched all eight greedy token IDs in the [Q4_K_M reference](../../tests/Switchyard.Tests/CoderTests.cs) on both CPU and CUDA. Expert overlap with the reference was 3,024 of 3,072 on CPU and 3,045 on CUDA. This short case exercises the fused path.

CPU and GPU attention can still produce different answers. In a synthetic 276-token prompt, two experts nearly tied for second place, and host and device attention chose different experts before and after the first optimization. The [regression test](../../tests/Switchyard.Tests/CudaTests.cs) keeps the original sparse cases and checks that longer prefix with all three experts active to isolate attention precision.

### Reproduce the CUDA comparison

Windows x64, Ryzen 7 5800X3D, RTX 3080 10 GB, .NET 10 Release. The baseline was Switchyard `e1b1db2` with the CPU tuning changes below. All six builds used the same [23.38 GiB Q6_K model](../guides/mixed-precision.md#try-a-map), Q8 activations, FP32 history, greedy sampling and no prompt reuse. None used an automatic tuning profile. The 6,144-position device window covered both requests. The model kept 1,368 of 6,144 experts on the GPU. The cap left 6,016 MiB for weights after 1,152 MiB for device KV.

```sh
switchyard serve "$model" --model-id bench --port 19147 --threads 8 \
  --batch-size 128 --activations q8 --kv-cache f32 --prompt-cache 0 \
  --cuda-mib 7168 --cuda-kv 6144 --cuda-placement rolling --cuda-routes "$routes" --monitor
```

Start a fresh service for each build. Use the same [routing calibration](../guides/placement.md) across builds. Our local trace had SHA-256 `61fe2971b50ddc9d4d719a7fad5cdbd3d19c7f4122a3a6794329c873dab6fac8`. Another trace can change placement and answers. The service warmed up on one token before timing. Run this in a second terminal, setting `build` to `baseline`, `optimized`, `split`, `pipelined`, `paired` or `read-ahead`.

```sh
python3 tests/longform/run.py --engine "$build" --port 19147 --model bench \
  --tasks deck poker --sizes 4096 --max-tokens 4096 --out "TestResults/$build"
# After all six captures
python3 tests/longform/compare.py TestResults/baseline TestResults/optimized
python3 tests/longform/compare.py TestResults/optimized TestResults/split
python3 tests/longform/compare.py TestResults/split TestResults/pipelined
python3 tests/longform/compare.py TestResults/pipelined TestResults/paired
python3 tests/longform/compare.py TestResults/paired TestResults/read-ahead
```

The client measured streams over an SSH tunnel. The presentation ran first, so rolling placement carried over to poker in each process. The baseline ran first, followed by the first optimization, split attention, the pipelined build, the paired build and the read-ahead build. These are pilot timings. Repeating in reverse build order would help estimate run-to-run variation. The CPU-only runs below produced different answers, so the CUDA comparison uses its own baseline.

## CPU prompt batch size

We kept the [Qwen3-Coder 30B Q6_K weights](../guides/mixed-precision.md#try-a-map), input, decoding policy and output limit fixed. We changed the CPU prompt batch size from 32 to 128. Larger batches give tokens more chances to share expert weight reads. They also use more scratch space. [Automatic tuning](../guides/tuning.md) can test 128 on long CPU prompts and rejects any trial that changes its reference token sequence.

| Task | Input tokens | Output tokens | First text at 32 | First text at 128 | Total at 32 | Total at 128 | Same answer bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Five-minute presentation | 4,117 | 582 | 158.3 s | 141.6 s | 221.3 s | 205.2 s | Yes |
| Poker CLI | 4,102 | 1,669 | 156.8 s | 140.5 s | 345.2 s | 331.7 s | Yes |

Across both requests, time to first text fell by 33.1 seconds (10.5%). Total time fell by 29.5 seconds (5.2%). The remaining time after first text rose by 3.5 seconds. Both answers matched byte for byte, including the mistakes. This sample shows a prefill gain. A larger test set is needed to assess general accuracy and sustained decode performance.

### Checks on other models

On an Apple M1 Pro, we checked the [pinned Granite 3.1 1B-A400M Q4_K_M and Qwen3-0.6B Q8_0](methodology.md#reference-artifacts) on the same four message packets, each rendered with the model’s chat template. Both CPU configurations used four workers, Q8 activations and FP32 KV. We compared the first 32 greedy steps per input after prefill. All 256 token IDs and all 256 full FP32 logit vectors matched bit for bit between batches 32 and 128. The [automated MoE test](../../tests/Switchyard.Tests/MoeTests.cs) also compares routing choices across batch boundaries.

In a separate 64-token direct answer check, Qwen3-0.6B kept the same strict outcomes at both settings on the [answer tasks](../../tests/qwen-quality.json) and [workflows](../../tests/qwen-workflows.json). Only 1 of 24 answers and 2 of 3 workflows passed at either setting. This small model leaves little room to detect regressions by counting lost passes alone.

## Separating model and input effects

This earlier comparison fixed the batch size at 32 and changed the entire model export. The [GGML Q4_K_M and LM Studio Q6_K files](../guides/mixed-precision.md#try-a-map) are 16.75 and 23.38 GiB. Different publishers supplied the files, and the conversion histories are unverified. We verified both file hashes against the [pinned digests](../../tests/mixed-precision/two.json). The rendered messages and ordered prompt token IDs matched across exports on each of these four inputs.

| Task | Input tokens | Q4 score | Q6 score | Q4 output tokens | Q6 output tokens | Q4 total | Q6 total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Poker control | 701 | 20 | 75 | 1,742 | 1,606 | 153.9 s | 152.6 s |
| Poker with archive | 4,102 | 10 | 15 | 1,679 | 1,669 | 312.4 s | 345.2 s |
| Deck control | 651 | 70 | 70 | 648 | 588 | 62.5 s | 63.9 s |
| Deck with archive | 4,117 | 61 | 58 | 651 | 582 | 199.4 s | 221.3 s |

**No answer cleared the strict checks.** All eight streams stopped normally. Time per successful result is undefined. The [100-point rubric](longform.md#score-partial-progress) measures partial progress. Poker ran in the isolated Python guest. The deck rubric uses literal checks and an unblinded assistant review worth up to 25 points, with no independent reviewer.

- **Poker.** Only Q6 on the control passed all ten individual rank checks. It still charged for an invalid deal, omitted the final hand and supplied incorrect worked examples. The other programs expected bare positions. In a separate replay with the command words removed where necessary, both Q4 programs returned ten correct ranks and the Q6 archive program returned nine. The original grades stand.
- **Deck.** The four decks supplied 196–291 spoken words against a minimum of 550. Both archive responses introduced services beyond the approved scope and omitted the action required after a privacy breach. A separate Q6 control changed the example duration from 50 to 60 seconds. The slide headings then totaled 300 seconds, but spoken words fell from 266 to 225. This sensitivity check is excluded from all engine timings above.

## CPU conditions

Windows x64, Ryzen 7 5800X3D, Switchyard `e1b1db2`, .NET 10 Release, CPU only, eight threads, AVX2, packed weights, Q8 activations and FP32 KV. Each request used greedy direct generation, no prompt reuse and a limit of 4,096 generated tokens. A warm-up request capped at eight output tokens preceded each capture group. The model was loaded before timing. A client over an SSH tunnel measured first nonempty text and the final stream marker. Q4 archive results came from an earlier run of the same build with the same packets and were graded again.

One request per setting gives a pilot measurement. Repeat with reversed order before estimating typical latency. Use the [capture and comparison procedure](longform.md#check-an-engine-optimization) and the [recorded measurements](coder-longform.csv) to audit a result. The CSV stores the message hash in `sha256`, the SHA-256 of the input IDs encoded as little-endian 32-bit integers where verified, and the hash of the visible UTF-8 answer in `answer_sha256`.
