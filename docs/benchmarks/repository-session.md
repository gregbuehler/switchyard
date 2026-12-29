# A repository review with Switchyard and llama.cpp

For the current comparison, see [five matched 32K sessions per engine](matched-session.md). The measurements below track experiments with different placements and batch limits.

**The eight-request session through 32K took 31.61 seconds** with [experimental Q8 streamed experts](#streamed-moe-prefill) on Qwen3-Coder 30B Q4_K_M. Three fresh servers each cleared 35 seconds. The [FP16 option](#fp16-projection-replay) also cleared 35 seconds on all three runs, with a median of **33.28 seconds**. The previous [Tensor Core attention run](#tensor-core-prefill) took 209.51 seconds. At a common 2,048-token batch limit Switchyard took 42.76 seconds and llama.cpp took 40.90. The fastest Switchyard configuration used a larger batch and extra GPU workspace.

**HTTP limit.** The original Switchyard server completed the 4K and 8K stages, then rejected the 16K request with HTTP 413. The standard and extended tables use an isolated Switchyard build with a larger request body limit. Current builds accept 1 MiB by default and need no patch. The live Pi test used the stock server.

## Streamed MoE prefill

We replayed the same eight requests, including generation, with a fresh process and an empty prompt cache per run. The [Windows host, model](#host-and-builds), GPU cap, transcript, sampling and cache settings were unchanged. Timings start with the first request and exclude model load and startup probes. The four middle columns show seconds to first visible text on each read. Session time sums all eight request durations.

| Configuration | 4K | 8K | 16K | 32K | Read waits | Session |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Switchyard attention only, 128](sessions/switchyard-tensor-32.jsonl) | 29.08 | 27.80 | 48.81 | 91.81 | 197.50 | 209.51 |
| [Switchyard streamed, 2,048](sessions/switchyard-moe-2048-32.jsonl) | 2.82 | 3.84 | 8.09 | 17.31 | 32.06 | 42.76 |
| [Switchyard streamed, 8,192 A](sessions/switchyard-moe-8192-a-32.jsonl) | 1.81 | 2.09 | 5.27 | 11.80 | 20.97 | 31.95 |
| [Switchyard streamed, 8,192 B](sessions/switchyard-moe-8192-b-32.jsonl) | 1.82 | 2.14 | 5.13 | 11.63 | 20.71 | 31.60 |
| [Switchyard streamed, 8,192 C](sessions/switchyard-moe-8192-c-32.jsonl) | 1.83 | 2.17 | 5.06 | 11.54 | 20.59 | **31.61** |
| [llama.cpp b13729, 512](sessions/llama-replay-32.jsonl) | 7.77 | 8.49 | 17.50 | 32.11 | 65.87 | 80.29 |
| [llama.cpp b13729, 2,048](sessions/llama-auto2048-32.jsonl) | 2.71 | 3.60 | 7.27 | 13.93 | 27.51 | 40.90 |
| [llama.cpp b13729, 4,096](sessions/llama-auto4096-32.jsonl) | 6.50 | 7.45 | 14.72 | 13.27 | 41.94 | 55.58 |
| [llama.cpp b13729, 8,192](sessions/llama-auto8192-32.jsonl) | 6.38 | 9.78 | 19.86 | 38.12 | 74.14 | 92.82 |

**What changed.** Switchyard keeps the 128-token CPU batch and rolling decode placement. For large reads, it now [streams experts to CUDA](../guides/cuda.md#large-moe-prompts) and multiplies batches of routed inputs using integer Tensor Cores. It also ranks tokens in parallel on the CPU and reads attention values in aligned 16-byte groups. Read waits fell from 197.50 s to 20.59 s in run C, the median by session time. That is about 1,552 new positions/s through first text. This includes the API, tokenization and caching. The whole session ran 6.63 times as fast as the earlier attention-only path.

**Memory and transfers.** All four streamed runs used 4,440.39 MiB of permanent weights, 3,264 MiB of device KV and two 40.5 MiB staging buffers inside the 7,786 MiB cap. This left 1,267 resident experts versus 1,299 without staging. Going from 2,048 to 8,192 increased device workspace from 372.24 to 858.63 MiB outside the cap and reduced expert uploads from 211.62 to 73.25 GB. The [counters](sessions/moe-counters.json) include calibration time, which ranged from 1.22 to 1.27 s. All four probes selected a cutoff of 128. These results depend on the card, host bandwidth, placement and prompt length.

**Outputs.** Each streamed replay reused 90,739 of 122,923 input positions and processed the same 31,972 new read positions through the fast path. The reviews added 212 fresh input positions. The four lookups passed, and all eight answers were identical across the streamed replays, with 330 generated review tokens. All four reviews changed from the previous Switchyard baseline and the 2,048-token peer. The 16K review still proposes three shared positions for branches diverging at the third. See [numerical and task checks](fidelity.md#streamed-experts) before drawing conclusions about quality.

**Reproduce.** Add `--cuda-moe-prefill 8192` or `--cuda-moe-prefill 2048` to the [Switchyard server command](#server-commands), leaving `--batch-size 128` in place. For the tuned peer add `-b 2048 -ub 2048` to the llama.cpp command. For the two larger peer tests raise both `-b` and `-ub` to the indicated value. The [peer study](llama-offload.md) details host operation offload and memory usage. The streamed rows used the same Windows Release executable with SHA-256 `2cf9ade649c0973e7f85ac02258ff4554690bb5f082463ca80badb9b268fe9db`.

After limiting the calibration KV allocation to the layers actually timed, separating the scheduler from the GPU implementation and adding counters to `top`, we ran a [final build check](sessions/switchyard-moe-final-32.jsonl) at 8,192. It took **32.22 s** with 20.57 s of read waits, 73.25 GB of expert uploads and identical answers to A, B and C. This check is separate from the three-run median. The final executable had SHA-256 `ffed3d1820ed41549d3d09b9f75265147ffa68da076492357e24eb021d2f1d25`.

```sh
dir=docs/benchmarks/sessions
python3 tests/sessions/compare.py "$dir/switchyard-moe-2048-32.jsonl" "$dir/switchyard-moe-8192-c-32.jsonl" --require-identical
python3 tests/sessions/compare.py "$dir/llama-auto2048-32.jsonl" "$dir/switchyard-moe-8192-c-32.jsonl"
```

### FP16 projection replay

For the [precision and capability comparison](fidelity.md#projection-precision) we ran a newer build with the same GGUF, hardware and 7,786 MiB cap. Start a new process for each run, with the same `$model` as in the server commands below.

```sh
switchyard serve "$model" --model-id bench --port 19147 --threads 8 \
  --activations q8 --kv-cache f16 --batch-size 128 --prompt-cache 65536 \
  --cache-continuations --cuda-graphs --cuda-flash --cuda-placement rolling \
  --cuda-kv 34816 --cuda-mib 7786 --monitor \
  --cuda-moe-prefill 8192 --cuda-moe-precision f16 --cuda-moe-min 512
```

The median session with the 512-token minimum took **33.28 s**, 1.67 s (5.3%) longer than the earlier streamed Q8 median. All three runs met the 35 s target. Their answers matched one another and the single 256-token run. The read columns below show seconds to first visible text. The full session includes all eight responses.

| FP16 minimum | 4K | 8K | 16K | 32K | Read waits | Session |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [256](sessions/switchyard-half-256-32.jsonl) | 2.11 | 2.15 | 5.31 | 12.01 | 21.57 | 33.50 |
| [512 A](sessions/switchyard-half-512-a-32.jsonl) | 1.98 | 2.26 | 5.31 | 12.05 | 21.60 | 33.82 |
| [512 B](sessions/switchyard-half-512-b-32.jsonl) | 2.03 | 2.12 | 5.30 | 11.98 | 21.43 | **33.28** |
| [512 C](sessions/switchyard-half-512-c-32.jsonl) | 1.95 | 2.26 | 5.32 | 11.90 | 21.44 | 33.13 |

The 512-token runs processed 31,972 new read positions and reused 90,739 cached positions each. All four lookups passed. The reviews generated 349 tokens, up from 330 with streamed Q8. Three reviews changed (4K, 16K and 32K). At 16K the answer still overcounts the shared prefix. We scored the lookups only, so use the [separate task results](fidelity.md#projection-precision) for evidence about capability.

The GPU now borrows space for the staging buffers from the vocabulary projection while that projection is idle. It retains 1,299 experts. The four reads together restored 324 MiB of projection data before generation. FP16 needs 918.63 MiB of device scratch, up from 858.63 MiB. The original Q8 measurements above predate this change in placement. The command with a 512-token minimum also splits the 8,489 new positions into two comparable batches. With a 256-token minimum it can run 8,192 then 297. This affects which experts must be uploaded. The 512-token runs transferred 75.02 GB of expert weights each.

## Standard session

One client streamed eight requests, each using the same history on both engines. A read introduced repository files and asked for a precise lookup. A follow-up asked for a technical review. The table shows incremental **time to first text** per request. Each row picks up where the previous one left off.

| Prompt positions on read | New positions | Switchyard read | llama.cpp read | New on follow-up | Switchyard follow-up | llama.cpp follow-up |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3,979 | 3,979 | 41.44 s | 7.91 s | 53 | 0.80 s | 0.57 s |
| 8,345 | 4,310 | 40.57 s | 8.73 s | 52 | 0.71 s | 0.56 s |
| 16,888 | 8,489 | 75.55 s | 17.52 s | 53 | 0.93 s | 0.57 s |
| 32,138 | 15,194 | 188.20 s | 32.05 s | 54 | 1.40 s | 0.62 s |

| Across the session | Switchyard | llama.cpp b13729 |
| --- | ---: | ---: |
| GPU weights | 4,521.39 MiB | 4,522.10 MiB |
| GPU KV | 3,264 MiB | 3,264 MiB |
| Experts on GPU | 1,299 rolling | 1,280 fixed |
| First text on all four reads, summed | 345.75 s | 66.21 s |
| New read tokens per second to first text | 92.5 | 482.9 |
| All four reviews, including generation | 13.50 s | 14.08 s |
| Review output tokens | 385 | 357 |
| Review tokens/s after first text | 39.44 | 30.00 |
| Exact lookups | 4/4 | 4/4 |
| **Total time** | **359.54 s** | **80.66 s** |

The reads added 31,972 fresh positions. Dividing that count by their combined first-text time gives an effective input rate, including template rendering, tokenization, cache operations, first-token sampling and HTTP overhead. These measurements do not isolate individual kernels. The rates suggest prioritizing batched prefill and checking where CPU expert work, attention and transfers spend time.

The aggregate review rate hides a change with depth. At 32K, Switchyard delivered 28.91 tokens/s after first text and llama.cpp delivered 29.34. Both generated short answers, 98 and 99 tokens respectively. All four reviews differed. Treat elapsed times as observed task costs. A repeat with identical answers is needed to isolate a small engine speedup.

Matching lookup results do not establish review quality. For example, both 16K reviews proposed reusing three positions between branches that already differed at the third position. Neither proposed a convincing check for stale KV values. The [source fixture](../../tests/sessions/run.py) and [Switchyard](sessions/switchyard-32.jsonl), [llama.cpp](sessions/llama-32.jsonl) and [stock](sessions/stock-8.jsonl) captures include the prompts' construction, timing, usage, digests and answer text.

## What changed during prefill

Each replay used the same model, [host and server settings](#host-and-builds) and frozen messages. The table separates the wait for the first visible text on each **read** from the elapsed time for **all eight requests**. Each row is one run. The llama.cpp and original Switchyard rows use the saved baseline.

| Build | 4K | 8K | 16K | 32K | Full session | Changed answers vs original Switchyard |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| [Original Switchyard](sessions/switchyard-32.jsonl) | 41.44 s | 40.57 s | 75.55 s | 188.20 s | 359.54 s | Reference |
| [New CUDA attention](sessions/switchyard-attention-32.jsonl) | 41.92 s | 40.32 s | 72.92 s | 162.26 s | 330.67 s | None |
| [New attention, AVX2 and CPU scheduling](sessions/switchyard-optimized-32.jsonl) | 28.81 s | 28.10 s | 61.26 s | 158.21 s | 289.44 s | None |
| [New attention and KV expert cache, earlier CPU kernels](sessions/switchyard-attention-cache-32.jsonl) | 22.37 s | 27.18 s | 65.98 s | 164.24 s | 292.91 s | 4K, 8K and 16K reviews |
| [Optimized build and KV expert cache](sessions/switchyard-optimized-kv-32.jsonl) | 20.96 s | 26.12 s | 64.83 s | 160.73 s | 285.29 s | 4K, 8K and 16K reviews |
| [llama.cpp b13729](sessions/llama-32.jsonl) | 7.91 s | 8.73 s | 17.52 s | 32.05 s | 80.66 s | Separate engine |

The new default execution path saved **70.10 s (19.5%)** with all eight answers byte-identical, 385 review tokens and 90,739 cached positions. First text across the four reads fell from 345.75 s to 276.38 s. The reviews ran at 38.84 tokens/s after first text, compared with 39.44 before. This run shows a prefill gain. It gives no evidence of faster decode. The optimized session still took 3.59 times as long as the peer.

The experimental [KV expert cache](../guides/cuda.md#borrowing-unused-kv-space) raised GPU assignments from 29.97% to 48.95% with both versions of the CPU kernels. It uploaded 1,245 temporary experts and reused those copies for 2,291,812 assignments. The biggest benefit came early while KV space was available. At the end, 121.5 MiB remained on loan. The lookup answers still passed. The 16K review still miscounted a shared prefix, and three changed reviews prevent claiming identical output. On the optimized build, the cache saved 9.84 s on the first two reads but added 6.09 s on the last two. The session finished 4.15 s sooner with 15 fewer review tokens. That small difference and the changed answers favor leaving the option off by default. To test it on the same workload, add `--cuda-kv-experts` to the standard server command and compare against the [optimized capture without borrowing](sessions/switchyard-optimized-32.jsonl).

### Tensor Core prefill

A fresh replay used the same [server commands](#server-commands) and GGUF. The first two rows used the same self-contained Switchyard executable, with `--cuda-tensor-prefill` added only for the experimental path. Each row represents one fresh server, one client and eight requests, with no competing evaluation process. The four depth columns measure seconds to first text on the reads. The session includes generation and all four follow-ups.

| Server | 4K | 8K | 16K | 32K | Effective read tokens/s | Session |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Ordered](sessions/switchyard-ordered-32.jsonl) | 28.95 | 28.38 | 61.85 | 158.55 | 115.1 | 290.88 s |
| [Tensor Core](sessions/switchyard-tensor-32.jsonl) | 29.08 | 27.80 | 48.81 | 91.81 | 161.9 | 209.51 s |
| [llama.cpp b13729](sessions/llama-replay-32.jsonl) | 7.77 | 8.49 | 17.50 | 32.11 | 485.4 | 80.29 s |

The new path saved **28.0% overall** and **42.1% on the 32K read**. The 4K read did not improve. Of 81.37 seconds saved, 80.23 came from reduced waits on the four reads. Review generation ran at 38.48, 38.06 and 30.45 tokens/s after first text respectively. All three runs reused 90,739 positions, passed the four exact checks and reported `stop`. The ordered run and llama.cpp each reproduced their own prior answers. The new path changed the 4K, 8K and 16K reviews. Its 16K answer still claimed four reusable positions for branches sharing only three. See the [numerical comparison and scored tasks](fidelity.md) before choosing this mode.

In a [separate replay with both experimental flags](sessions/switchyard-tensor-kv-32.jsonl), `--cuda-kv-experts` raised the share of GPU assignments from 30.87% to 47.41%. The four read waits totaled 168.18 s. All four lookups passed, but the 8K review ended mid-sentence at the 384-token limit. The comparator rejected it. Its elapsed time of 184.89 s is excluded from the completed-session comparison.

The [Tensor Core kernel](../../src/Switchyard/Cuda/TensorPrefill.cuh) rounds its matrix inputs to FP16. With 32 query heads, four KV heads, width 128 and a full batch of 128, the existing workspace held three splits. On the same RTX 3080 we timed head preparation, attention and synchronization with synthetic data already on device. Each entry is the median of seven calls. These timings exclude projection, transfers and expert work. A concurrent CPU reference job could affect host scheduling during this microbenchmark.

| Prior positions | Ordered | Tensor Core | Largest absolute output difference |
| ---: | ---: | ---: | ---: |
| 4,096 | 2.974 ms | 0.395 ms | 0.00003754 |
| 16,384 | 12.689 ms | 1.260 ms | 0.00001929 |
| 32,640 | 22.560 ms | 2.491 ms | 0.00001314 |
| 65,408 | 45.701 ms | 4.968 ms | 0.00000984 |

### Isolating the kernels

- The [grouped attention kernel](../../src/Switchyard/Cuda/GroupedAttention.cuh) now scores two keys per warp. On the RTX 3080 we timed a single layer with 32 query heads, four KV heads, width 128 and FP16 history. At 128 new positions and 32,640 prior positions it went from 28.89 to 23.22 ms. At 65,408 prior positions it went from 58.60 to 45.78 ms. The benefit depends on grid size. At 48 new positions after 32,000 it went from 9.95 to 10.22 ms. No output elements differed in these tests.
- The [batched Q4_K kernel](../../src/Switchyard/Cpu/KQuantOctet.cs) processes eight inputs together. On one Ryzen worker with Q8 activations, a 768-row × 2,048-column projection took 266 µs for eight positions, down from 518 µs. With 16 positions it took 530 µs, down from 1,046 µs. These are medians of 15 alternating windows of four projections with tiered compilation disabled, including activation packing and excluding quantization. The test checked each output against the single-position kernel. End-to-end runs used normal .NET settings.

## Live edit

| Pi 1.12.0 with read, edit and verification | Stock Switchyard | llama.cpp b13729 |
| --- | ---: | ---: |
| Time including client startup | 57.6 s | 24.0 s |
| File matches required bytes | Yes | Yes |
| Tool sequence | Read, edit, read | Read, edit, read |

This was one [guarded Pi run](#live-pi-check) per engine. The client drove the tool loop, including a second read of the edited file. One bounded repair cannot establish general coding ability. It does exercise the API, tool formatting, prefix reuse and latency of a completed task.

## Prompt batch check

The [follow-up scheduler investigation](llama-offload.md) varies the microbatch independently of the logical batch. At a microbatch of 2,048 the full llama.cpp session took 40.90 s. The trace shows which device runs expert projections for host-resident weights.

We also replayed just the first four requests through 8K on fresh processes. The two read requests added the same 8,289 tokens in every run. These times sum the two waits for first text, excluding the follow-up requests and subsequent generation.

| Engine | Batch settings | First text on two reads | Effective new tokens/s |
| --- | --- | ---: | ---: |
| [llama.cpp](sessions/llama-32.jsonl) | Default 2,048, microbatch 512 | 16.64 s | 498 |
| [llama.cpp](sessions/llama-batch128-8.jsonl) | `-b 128 -ub 128` | 46.76 s | 177 |
| [Switchyard stock](sessions/stock-8.jsonl) | `--batch-size 128` | 84.50 s | 98 |
| [Switchyard stock](sessions/switchyard-batch512-8.jsonl) | `--batch-size 512` | 88.59 s | 94 |
| [Switchyard optimized](sessions/switchyard-optimized-32.jsonl) | `--batch-size 128` | 56.91 s | 146 |
| [Switchyard optimized](sessions/switchyard-optimized-batch512-8.jsonl) | `--batch-size 512` | 54.37 s | 152 |

The engines schedule work differently even with the same numerical batch limit. Reducing both llama.cpp settings increased the combined wait by a factor of 2.81. At 128, the stock Switchyard wait was still 1.81 times as long. Increasing the Switchyard batch to 512 added 4.09 s on the original build. On the optimized build, 512 saved 2.54 s. All four outputs matched byte for byte. This small single-run difference needs replication before picking a different batch size. The full 32K replays used 128. To reproduce this check, keep the same memory and placement settings and pass `--max-k 8` to the collector.

## Extended session

We sent the full transcript and additional files in a single cold request to each fresh server, then asked a follow-up. This is a separate configuration. It measures the cost of opening an existing large conversation, so its elapsed time cannot be added to the standard run.

| Measurement | Switchyard, isolated build | llama.cpp b13729 |
| --- | ---: | ---: |
| GPU KV, 65,536 positions | 6,144 MiB | 6,144 MiB |
| GPU weights | 1,605.39 MiB | 1,606.10 MiB |
| Experts on GPU | 147 rolling | 128 fixed |
| First text, 63,728 new positions | 1,055.29 s | 168.81 s |
| First text, follow-up with 60 new positions | 3.07 s | 0.88 s |
| Review tokens | 71 | 82 |
| Both requests | 1,066.66 s | 173.35 s |

Both lookups returned 128, the memory target near the start of the first packet. Both engines restored 63,731 cached positions. The free-form responses differed. Switchyard generated its review at 9.03 tokens/s after first text and llama.cpp at 23.11. Switchyard assigned only 2.23% of expert work to the device across these two requests. The deeper history and reduced expert budget both changed, so this comparison cannot isolate their individual effects.

### Updated 64K run with the KV expert cache

The [optimized build with `--cuda-kv-experts`](sessions/switchyard-optimized-kv-64.jsonl) took **827.84 s** for the pair, 22.4% less time than the baseline. It reached first text after 817.16 s on the cold read and 2.06 s on the follow-up. The lookup returned 128 and the follow-up reused 63,731 positions. Its 74-token review differed from the original 71-token answer. Both cited the 128 MiB target and a comparison against host attention. Decode after first text stayed near 9 tokens/s. This comparison combines the CPU, scheduling, attention and cache changes. It cannot isolate how much each contributed.

The permanent placement still held 147 experts. The GPU handled 48.50% of assignments across the two requests, up from 2.23%. The cache uploaded 2,285 experts (5.65 GiB) and later reused them for 11,280,752 assignments. It held 121.5 MiB by the last sample. As KV grows, less space remains for expert copies and each query reads more history. The decline in throughput beyond 32K remains visible.

### Tensor Core prefill at 64K

Adding `--cuda-tensor-prefill` to the extended server with `--cuda-kv-experts` cut the [two-request time](sessions/switchyard-tensor-kv-64.jsonl) to **376.70 s**. That is 54.5% less time than the earlier optimized KV cache run and 2.17 times the saved llama.cpp time. The read reached first text after 366.34 s and returned 128. The follow-up restored 63,731 positions, reached first text after 1.02 s and completed with 83 tokens at 9.12 tokens/s after first text. The review changed. Both responses finished normally. The earlier comparison runs are archived, and each configuration has only one observation.

The GPU handled 48.44% of expert assignments. The biggest prefill gain came late, when most expert assignments ran on CPU. The last 16K improved from roughly 53 to 138 positions/s with almost unchanged placement. The [progress samples](sessions/tensor-kv-64.csv) still show a large gap to llama.cpp early in the read, when the KV expert cache has plenty of space.

### Reading speed within the cold request

| Position range | Original positions/s | Optimized + KV experts, positions/s | GPU share | Tensor Core + KV experts, positions/s | GPU share | llama.cpp positions/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Through 16K | 80 | 146 | 73.7% | 215 | 74.7% | 421 |
| 16K to 32K | 77 | 91 | 62.7% | 197 | 62.2% | 396 |
| 32K to 48K | 56 | 66 | 39.7% | 168 | 38.5% | 359 |
| 48K to end | 42 | 53 | 16.8% | 138 | 16.7% | 340 |

These are **approximate progress rates**. For Switchyard, we sampled `cuda.attentionTokens` every ten seconds during prefill and divided by 48 layers. For llama.cpp we used prompt progress and elapsed times from its verbose log. Each rate uses the first and last available samples inside that range. The GPU share divides the change in device assignments by the change in total assignments between those samples. See the [original samples](sessions/prefill-64.csv) and [updated counters](sessions/optimized-kv-64.csv). The two sources count progress at different points during processing. Use the client-level times above for cross-engine comparisons.

To rerun this pair, change the server commands below. For Switchyard use `--cuda-kv 65536 --cuda-mib 7750`. For llama.cpp use `-c 65536 -ncmoe 47`. Launch fresh processes and pass `--max-k 64 --only-last` to the collector. Compare against the [Switchyard](sessions/switchyard-64.jsonl) or [llama.cpp](sessions/llama-64.jsonl) capture.

To replay the optimized 64K run, add `--cuda-kv-experts` to the extended Switchyard command above. For a progress trace on Switchyard, pass `--sample-cuda 48` to the collector and enable `--monitor` on the server. Supply the number of executing layers for the model under test. Use one client with device attention active on every layer throughout the request. The collector samples every ten seconds, subtracts the counters observed immediately before each request and writes a per-request CSV alongside the response. The position count excludes prior requests and warm-up. The borrowed byte count is instantaneous. The counters can be partway through a layer or a pair of prompt batches.

## How to rerun

The [session collector](../../tests/sessions/run.py) reads source from Git revision `e1b1db290e1358b531e99a5e9b3c6abb4a286827`. Make that commit available locally. No checkout is needed. Each request streams through `/v1/chat/completions` with temperature zero, a 384-token limit, cache reuse and usage reporting. Client time starts immediately before the HTTP request and ends at the SSE completion marker. First text means the first nonempty content delta. The review rate pools output tokens after the first across reviews and divides by the corresponding time from first text to stream end. SSE chunks can contain multiple tokens.

Each stage adds real source files to a simulated cache investigation, asks for a precise answer and follows up with a short code review. Later turns use a fixed transcript of earlier answers so the two engines receive byte-identical requests even when they write different reviews. This models a growing conversation with short branches. It does not replay private user activity. The Pi check below uses the model's own tool calls.

### Host and builds

We used one Windows x64 host with a Ryzen 7 5800X3D, 128 GiB RAM and an RTX 3080 with 10 GiB VRAM running driver 621.14. The same client on a Mac contacted each loopback server through the same SSH tunnel. One server at a time, one slot, eight CPU workers, FP16 key and value storage, no route calibration. Timings exclude loading and server startup. The GPU budget here covers model weights and KV. Each runtime also allocates scratch and driver memory.

- We used Qwen3-Coder-30B-A3B-Instruct Q4_K_M, 17,988,419,552 bytes. SHA-256 `f6050b4da22869aa3fb9d94bb3314e9fc5a027d4741c1f97761c387d6b2b2335`.
- The peer was [llama.cpp b13729](https://github.com/ggml-org/llama.cpp/releases/tag/b13729), commit `a7309679f`, Windows x64 CUDA 13.5. The server reported a batch of 2,048 and microbatch of 512 with Flash Attention enabled. `-ncmoe 38` places experts from the first 38 layers on the CPU.
- Switchyard used the local working tree with changes beyond `e1b1db2`, .NET SDK 10.0.106, Release, self-contained win-x64. The server uses 128-token prompt batches, Q8 activations, Flash-Decoding, graph replay and rolling expert placement. The two executables have SHA-256 `2167f25bcbba77e7e7f7d029c4322086f19bfd36a1ba2a07d83f7849c124c27f` (stock) and `428983049bc392f835c92924c886b79431a3400de1a61e53ece211680b66d618` (test build).

The follow-up replays used the same toolchain and server flags. The optimized executable had SHA-256 `47fa12a54acba380ee55094149ba90bb20a988293751714837c222d469ec8fb6`. To reproduce the default comparison, run the commands below with the current code and add `--require-identical` to the comparison. The attention-only and earlier CPU runs were intermediate builds, included to help attribute the changes.

### Server commands

Start a fresh process for each capture. Use the same local GGUF and the same served model ID. Run these commands separately.

```sh
llama-server -m "$model" --offline --host 127.0.0.1 --port 19147 --alias bench \
  -np 1 -t 8 -tb 8 -c 34816 -ctk f16 -ctv f16 -fa on --fit off -ngl 99 \
  -ncmoe 38 --cache-ram 6144 --load-mode none -lv 4

switchyard serve "$model" --model-id bench --port 19147 --threads 8 \
  --activations q8 --kv-cache f16 --batch-size 128 --prompt-cache 65536 \
  --cache-continuations --cuda-graphs --cuda-flash --cuda-placement rolling \
  --cuda-kv 34816 --cuda-mib 7786 --monitor
```

The 16K read request is 84,137 bytes. With the original 65,536-byte HTTP body limit, Switchyard returned HTTP 413 before inference. To measure larger inputs we built a temporary copy of the project with just `server.Limits.MaxRequestBodySize` in [Service.cs](../../src/Switchyard/Http/Service.cs) changed from `64 * 1024` to `1024 * 1024`. The first four responses matched the stock build byte for byte, with equal token and cache counts. That 1 MiB limit now ships in the server.

### Capture and compare

Use Python 3.9 or later. Set `label` to a new directory name for every capture. For a quick check use `--max-k 4`, or use `--max-k 8` to repeat all four requests the original service completed. Use `--max-k 32` for the complete standard session.

```sh
python3 tests/sessions/run.py --engine "$label" --out "TestResults/$label" --max-k 32
python3 tests/sessions/compare.py docs/benchmarks/sessions/switchyard-32.jsonl "TestResults/$label"
```

Add `--prefix` to the comparison command when a quick run contains only the first one or two stages. It still requires the same starting request and complete read/review pairs. The [comparison](../../tests/sessions/compare.py) checks that the two request sequences, hashes, prompt token counts and stop conditions match. It flags failed source lookups and lists changed answers. Add `--require-identical` for a same-engine speed change that must preserve visible output and token counts. Recheck the model hash and settings separately. Review free text for correctness before attributing quality gains. For small improvements, repeat in alternating order on an idle host.

### Live Pi check

With Pi 1.12.0 (`@earendil-works/pi-coding-agent`) and the 34,816-position configuration, run this after the session on each server.

```sh
python3 tests/pi_coder.py --cache-fix --model bench --port 19147
```

[The test](../../tests/pi_coder.py) makes a fresh copy of the pinned `PromptCache.cs` with the upper page limit changed from 512 to 1,024. The agent gets a bug report and access to only that file through read and edit tools. The test requires a read, one edit and a verification read, a normal stop and byte-for-byte restoration of the source. It never runs model-generated code. The clock includes Pi startup and tool handling. Pi ran on the stock Switchyard server after its rejected 16K request and on llama.cpp after its 32K review. The engines render their own tool templates.
