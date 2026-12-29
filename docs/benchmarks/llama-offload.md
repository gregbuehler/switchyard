# Where llama.cpp runs host-resident experts

On the [Coder 30B test host](repository-session.md#host-and-builds), **llama.cpp runs the large prompt batches on CUDA even when most expert weights live in system RAM**. It changes back to hybrid execution during single-token generation. The resident expert count alone tells us little about the prompt path.

## Full 32K session

The [eight-request replay](repository-session.md#how-to-rerun) processed identical requests on one Windows desktop with a Ryzen 7 5800X3D, RTX 3080 and Qwen3-Coder 30B A3B Q4_K_M. Each run restored 90,739 positions, completed all eight turns and passed all four source lookups. Read wait sums time to first text across 31,972 new positions. Total includes four reviews. Review rate is measured after first text.

| Engine and configuration | Read wait | Review tokens/s | Total |
| --- | ---: | ---: | ---: |
| [Switchyard with Tensor Core attention, batch 128](sessions/switchyard-tensor-32.jsonl) | 197.50 s | 38.06 | 209.51 s |
| [Switchyard with streamed experts, 2,048](sessions/switchyard-moe-2048-32.jsonl) | 32.06 s | 39.69 | 42.76 s |
| [Switchyard with streamed experts, 8,192, median session](sessions/switchyard-moe-8192-c-32.jsonl) | 20.59 s | 39.41 | 31.61 s |
| [llama.cpp, 512, host operation offload disabled](sessions/llama-host512-32.jsonl) | 194.83 s | 26.73 | 210.52 s |
| [llama.cpp, 512, default](sessions/llama-replay-32.jsonl) | 65.87 s | 30.45 | 80.29 s |
| [llama.cpp, 1,024](sessions/llama-auto1024-32.jsonl) | 40.65 s | 30.00 | 56.00 s |
| [llama.cpp, 2,048](sessions/llama-auto2048-32.jsonl) | 27.51 s | 30.86 | 40.90 s |
| [llama.cpp, 4,096](sessions/llama-auto4096-32.jsonl) | 41.94 s | 31.01 | 55.58 s |
| [llama.cpp, 8,192](sessions/llama-auto8192-32.jsonl) | 74.14 s | 26.86 | 92.82 s |

The difference between the two 512 runs is 128.96 s of read wait. The original Switchyard gap to the 512 default was 131.63 s. The offload effect is large enough to account for nearly the entire gap in this workload. This comparison cannot isolate a particular kernel or predict how much a port would save.

The attention-only and default 512 runs form the earlier [paired baseline](repository-session.md#tensor-core-prefill). Keep the 512 default for continuity and track the tuned peer separately. The faster 2,048 run used 563.18 MiB of CUDA compute buffers versus 270.80 MiB at 512. The 1,024 and 2,048 microbatches changed all four review texts relative to the default. At 2,048 the reviews used 324 tokens versus 357 by default. The large improvement in read wait is independent of review length because the transcript is fixed. Free-form review quality was not scored.

At 4,096 we raised the logical and physical batch limits together. The server reported 952.08 MiB of CUDA compute buffers. Read waits were 6.50, 7.45, 14.72 and 13.27 s. Only the last review changed relative to 2,048. At 8,192 the CUDA compute buffer grew to 2,116.72 MiB and three reviews changed from 2,048. The reported weights, KV and compute buffers together exceeded the 9,097 MiB reported free at startup. Memory pressure is a plausible factor. These single runs cannot establish the cause of the slowdown.

To rerun, keep the [server settings](repository-session.md#server-commands) and set `-b 2048` explicitly for the runs through 2,048. Change only `-ub` and, for the host control, add `--no-op-offload`. For 4,096 or 8,192 set both limits to that value. Start a new server for each row. Use the collector with `--max-k 32` for this table or `--max-k 8` for the batch study below. Compare with `python3 tests/sessions/compare.py docs/benchmarks/sessions/llama-replay-32.jsonl PATH` and add `--prefix` for the short runs.

## Dispatch trace

We traced llama.cpp [b13729](https://github.com/ggml-org/llama.cpp/commit/a7309679fed956cbe27856a5e013835b8c658db5) using the [standard server command](repository-session.md#server-commands), including `-ngl 99 -ncmoe 38`. The model has 48 layers with three routed matrix operations each (gate, up and down). The table counts the assigned backend of the 144 `MUL_MAT_ID` nodes per graph. Each operation can process many routed tokens and expert IDs.

| Input to the graph | CPU | CUDA |
| --- | ---: | ---: |
| 31 positions | 114 | 30 |
| 32 positions | 0 | 144 |
| 512 positions | 0 | 144 |
| Next single token after each prompt | 114 | 30 |

To reproduce, set `GGML_SCHED_DEBUG=2` in the server process and change `-lv 4` to `-lv 5`. Send three separate `/completion` requests with `prompt` set to lists of 31, 32 and 512 copies of token ID 1000, `n_predict` 2, `cache_prompt` false and temperature zero. In the [scheduler log](https://github.com/ggml-org/llama.cpp/blob/b13729/ggml/src/ggml-backend.cpp#L1463-L1503), start at each new request, skip startup reservations and group the node lines by graph beginning at split zero. These synthetic requests exercise dispatch only. All timings below used real source files and normal logging.

## How the source explains it

1. [`-ncmoe`](https://github.com/ggml-org/llama.cpp/blob/b13729/common/arg.cpp#L2851-L2860) overrides where weights are stored. The [backend scheduler](https://github.com/ggml-org/llama.cpp/blob/b13729/ggml/src/ggml-backend.cpp#L1433-L1445) can place a host weight operation on a higher-priority device. The [CUDA test](https://github.com/ggml-org/llama.cpp/blob/b13729/ggml/src/ggml-cuda/ggml-cuda.cu#L4169-L4188) uses the token dimension of an indexed matrix multiply. Its [default threshold](https://github.com/ggml-org/llama.cpp/blob/b13729/ggml/src/ggml-cuda/ggml-cuda.cu#L215-L218) is 32. The best crossover for another backend or machine may differ.
2. [The expert copy callback](https://github.com/ggml-org/llama.cpp/blob/b13729/src/llama-context.cpp#L3580-L3671) reads routing IDs back, synchronizes, marks the experts needed in the microbatch and coalesces adjacent weight ranges for asynchronous uploads. No optional MoE cache was configured. A large batch can use most experts in a layer. The payoff is how many tokens share the transfer. The [upstream revision reviewed](https://github.com/ggml-org/llama.cpp/blob/4ce0974e706b419540b3b3e94d08210963761654/src/llama-context.cpp#L3747-L3838) retains this design.
3. The [CUDA matrix dispatcher](https://github.com/ggml-org/llama.cpp/blob/b13729/ggml/src/ggml-cuda/mm.cu#L607-L660) has a quantized matrix-matrix path for routed projections. It [builds tiles by expert and quantizes shared inputs once per token](https://github.com/ggml-org/llama.cpp/blob/b13729/ggml/src/ggml-cuda/mmq.cu#L335-L404) for each applicable multiplication. Its [matrix instruction support](https://github.com/ggml-org/llama.cpp/blob/b13729/ggml/src/ggml-cuda/mmq-config.cuh#L107-L118) is separate from Flash Attention. We traced device placement. We did not collect a hardware instruction trace.

## Controlled batch comparison

We held the logical batch at 2,048, changing only the microbatch (`-ub`) and [host operation offload](https://github.com/ggml-org/llama.cpp/blob/b13729/common/arg.cpp#L3060-L3067). Each configuration started a new process. All llama.cpp configurations used 4,522.10 MiB of resident GPU weights and 3,264 MiB of device KV. Scratch varies. Each cell sums the waits for first text on the [4K and 8K repository reads](repository-session.md#prompt-batch-check), totaling 8,289 new positions. Both intervening and final reviews were generated. Each run passed both lookups, though review text varied.

| Microbatch | Default offload | `--no-op-offload` |
| ---: | ---: | ---: |
| 128 | [46.86 s](sessions/llama-auto128-8.jsonl) | [62.73 s](sessions/llama-host128-8.jsonl) |
| 512 | [16.28 s](sessions/llama-auto512-8.jsonl) | [49.00 s](sessions/llama-host512-8.jsonl) |
| 1,024 | [9.77 s](sessions/llama-auto1024-8.jsonl) | Unmeasured |

At 512 the offload switch changes read time by a factor of 3.01. At 128 the factor is only 1.34. Disabling offload leaves GPU-resident work on CUDA and affects all eligible host operations. This experiment measures their combined effect. With eight choices among 128 experts, the average number of assignments per expert per layer rises from 8 to 32 to 64 as the batch grows. The actual distribution is uneven. These are single observations on a discrete GPU.

## Implications for Switchyard

The [Switchyard Tensor Core run](sessions/switchyard-tensor-32.jsonl) spent 56.88 s on those two reads. The [routing code](../../src/Switchyard/Runtime/ExpertRouting.cs) sends resident or explicitly staged experts to CUDA. The default benchmark used neither temporary slots nor borrowed KV. The [fixed staging policy](../../src/Switchyard/Cuda/CudaExpertStreaming.cs) in the separate streaming experiment filters by reuse and available space. [Grouped CUDA projections](../../src/Switchyard/Cuda/Projection.cu) currently reuse each unpacked K block across at most four positions. The experimental Tensor Core flag accelerates attention only.

The [new prompt path](repository-session.md#streamed-moe-prefill) applies a separate policy to large batches. At a common limit of 2,048 positions Switchyard still spent 4.55 s longer waiting for first text across the reads. Its faster review generation narrowed the total difference to 1.86 s. Moving to 8,192 cut expert uploads from 211.6 GB to 73.2 GB. That run used 858.63 MiB of GPU scratch. The fastest measured peer used a 2,048 microbatch and 563.18 MiB of CUDA compute buffers. The runtimes account for temporary memory differently. Each peer setting was measured once, so 2,048 is the fastest observed configuration on this host.
