# Mixed CPU and GPU execution

## Returning expert results from CUDA

When a token uses both CPU and GPU experts, Switchyard used to copy each downloaded vector from pinned memory to a host array and read it again during reduction. The [mixed reduction](../guides/cuda.md#combining-cpu-and-gpu-experts) now reads directly from pinned memory. For larger batches the CPU workers divide tokens among themselves. CUDA can also combine leading ranks before transfer. The two devices still evaluate every selected expert, with the same weights and addition order.

### 4K requests on a discrete GPU

We used the [rolling-placement protocol](coder-longform.md#reproduce-the-cuda-comparison) with `--cuda-graphs`, Qwen3-Coder 30B A3B and two GGUF encodings on Windows x64, .NET 10, a Ryzen 7 5800X3D and an RTX 3080. Each process used eight CPU workers, 128-token batches, Q8 activations, FP32 KV, a 7,168 MiB CUDA cap and 6,144 device KV positions. Q4_K_M fit 1,889 experts and Q6_K fit 1,368. These measurements apply to this discrete GPU setup.

Start a fresh service for each test, with prompt caching disabled. Run the presentation first (4,117 input tokens), then poker (4,102). Rolling placement persists between requests. Compare the captured directories with [compare.py](../../tests/longform/compare.py). We also compared the response files byte for byte.

### Transfer counters

Subtract the values at the start of the first request from the final `cuda` counters at `/switchyard/v1/status` after both requests. This excludes the one-token warm-up. The counters measure payload bytes requested by the runtime. They do not measure physical bus transactions or CPU memory bandwidth.

| Encoding | GPU to CPU before | GPU to CPU after | Reduction | Additional CPU to GPU | Extra launches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M | 20,201,221,632 B | 19,574,672,896 B | 3.10% | 488,448 B | 2,091 |
| Q6_K | 19,038,318,080 B | 18,659,782,144 B | 1.99% | 307,960 B | 1,613 |

The extra uploads carry routing weights. A single additional kernel per eligible layer and batch reduces the leading ranks, and a single download returns their sums alongside remaining GPU results. Both builds recorded the same assignment totals and expert replacements for each model. The [mixed prefill test](../../tests/Switchyard.Tests/CudaTests.cs) checks the exact byte savings and logits with the CPU expert in different rank positions.

### Time to answer

Each row covers two completed streams. First text and wall time are sums across the requests, excluding model load. The rate after first text divides the remaining output tokens by the remaining stream time. The control copied GPU results into host arrays and reduced all mixed ranks on the CPU. Both builds returned identical text and token counts within each encoding, with 599 and 1,620 output tokens for Q4_K_M and 622 and 1,981 for Q6_K. All streams ended at a stop token.

| Encoding | Build | First text | Wall time | Tokens/s after first text |
| --- | --- | ---: | ---: | ---: |
| Q4_K_M | Control | 70.33 s | 115.61 s | 48.96 |
| Q4_K_M | Direct CPU reduction only | 69.46 s | 114.27 s | 49.48 |
| Q4_K_M | Mixed reduction | 67.85 s | 112.95 s | 49.16 |
| Q4_K_M | Control, repeat | 73.10 s | 119.08 s | 48.21 |
| Q4_K_M | Mixed reduction, repeat | 68.28 s | 113.52 s | 49.01 |
| Q6_K | Control | 61.18 s | 126.42 s | 39.87 |
| Q6_K | Mixed reduction | 57.49 s | 122.61 s | 39.94 |

The initial control timings came from the preceding benchmark session with the same settings. The intermediate Q4_K_M build used direct CPU reduction and the compact host layout without reducing leading ranks on CUDA. It transferred exactly as many bytes as the control.

The total time fell by 2.3% and 4.7% in the two Q4_K_M comparisons, and by 3.0% in the single Q6_K comparison. The Q4_K_M control times varied by 3.0%, so the size of the gain is uncertain. The transfer counts repeated exactly. Most of the time saved came before the first visible text. The measurements give little evidence of a sustained decode speedup. The comparison checks output preservation on these prompts only.

### Where time went

In separate instrumented builds, we timed the work after the stream fence on a 940-token Q4_K_M prompt. Copying the vectors took 148.8 ms and combining them took another 160.7 ms. Reading directly from pinned memory and dividing the tokens among CPU workers took 85.8 ms combined. Those timings are from a repeated prefill, before enabling GPU prefix reduction. The instrumented build also tested parallel staging of replacement weights. That increased the time spent staging weights during decode, so we kept the existing staging path.

The transfer counters isolate the difference from combining leading ranks on the GPU. The complete HTTP times also include CPU reduction, prompt processing, rolling placement, synchronization and generation. They cannot isolate the latency saved by transferring fewer bytes alone.

## Background expert uploads

Both builds use the mixed reduction above. The control packs each replacement on the decode thread and queues an asynchronous copy. The new build moves packing and copy submission to a [dedicated worker](../guides/cuda.md#small-inputs-and-expert-uploads). The same rolling policy selects the replacements. The device allocation, staging capacity and number of copy streams stay fixed.

### Decode probe

We ran Q4_K_M with the same device and settings as above. A diagnostic program used the first 280 and 4,000 characters of the 4K presentation user message as raw prompts, in that order, in a fresh process per run. We ran the control followed by the worker, then repeated them in reverse order. It allowed 4,096 output tokens, sampled the first token and timed 512 subsequent calls to `Decode` per prompt. The first token, token ID sequences, ranked expert IDs and weights, and every output logit matched bit for bit across builds. We compared SHA-256 digests of the output arrays and route observations. The timer includes the routing observer and excludes hashing the output arrays. Each run made 2,486 expert replacements.

| Run order | Prompt tokens | Control placement | Worker placement | Control decode | Worker decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| Control first | 55 | 436.5 ms | 47.5 ms | 7.747 s | 7.465 s |
| Control first | 940 | 275.6 ms | 18.7 ms | 7.326 s | 7.062 s |
| Worker first | 55 | 412.1 ms | 49.6 ms | 7.672 s | 7.524 s |
| Worker first | 940 | 252.7 ms | 18.5 ms | 7.227 s | 7.138 s |

For 1,024 steps, foreground placement averaged 688 ms on the control and 67 ms on the worker build. Some work now runs during the next token, and a consumer may still wait at the first use of a new expert. Elapsed decode time fell by 3.6% in the first comparison and 1.6% in the second, averaging **14.99 s to 14.59 s** across both comparisons (2.6% less time).

### Long responses with rolling placement

We repeated the [4K protocol](#4k-requests-on-a-discrete-gpu) with fresh control and worker builds. Each row combines the presentation and poker requests. Times exclude load. Rates combine the two streams after first visible text. Each build ran once per encoding.

| Encoding | Build | First text | Time after first text | Tokens/s after first text | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| Q4_K_M | Control | 67.12 s | 45.00 s | 49.27 | 112.11 s |
| Q4_K_M | Worker | 70.65 s | 44.05 s | 50.33 | 114.70 s |
| Q6_K | Control | 58.80 s | 67.28 s | 38.66 | 126.09 s |
| Q6_K | Worker | 58.18 s | 63.98 s | 40.65 | 122.16 s |

Throughput after first text rose by 2.2% on Q4_K_M and 5.2% on Q6_K. The Q4_K_M requests took 2.58 seconds longer overall because they spent 3.53 more seconds waiting for first text. The worker only starts at the first replacement during decode. The Q6_K requests took 3.93 seconds less overall. These are small samples with variable prompt times.

All four answers matched the corresponding controls byte for byte. The runs had identical expert assignment counts, transfer volumes, kernel launch counts and graph replay counts within each encoding. Both builds exchanged 8,593 experts on Q4_K_M and 10,493 on Q6_K. The [worker tests](../../tests/Switchyard.Tests/ExpertUploadWorkerTests.cs) check failure propagation, per-expert readiness and shutdown. The [CUDA tests](../../tests/Switchyard.Tests/CudaTests.cs) exercise cancellation, graph replay and slot reuse even when a whole batch of uploads goes unused.
