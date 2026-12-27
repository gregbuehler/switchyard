# MoE performance on a desktop

> **Historical measurements.** See the [benchmark index](../README.md) for current checks and the [CLI reference](../../guides/cli.md) for available options.

The [pinned Qwen3-Coder-30B-A3B-Instruct Q4_K_M](../methodology.md#reference-artifacts) has about 17 GiB of packed weights. These measurements use eight CPU threads on a Ryzen 7 5800X3D and, for hybrid runs, an RTX 3080 with a 6 GiB **weight** cap. Host memory holds the full model and FP32 KV. This is one Windows test machine. The runtime accepts other budgets and does not require a particular CPU or GPU pairing.

**Recommendation.** Start with the default round-robin placement. Test calibration on a separate workload before adopting it. Balanced placement had the best raw decode speed here. Round-robin finished the scored workload sooner with fewer generated tokens.

For longer responses, see [sustained MoE decode](sustained-moe.md) for a separate comparison with rolling expert placement and the same llama.cpp peer. The [CUDA follow-up](cuda-decode.md) repeats that comparison with faster kernels.

## Time per correct answer

The [ten questions](../../../tests/qwen-answers.json) cover extraction, arithmetic, code reading and classification. We ran one greedy pass for each configuration with a 32-token cap and no prompt reuse. All configurations passed the same seven cases. The two calibrated configurations used a trace from a separate code completion. Times include failed attempts, exclude loading and warm-up, and divide by seven.

| CPU + CUDA | Correct | Truncated | Generated | Total s | ms per correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prior `10c9788` | 7/10 | 1 | 64 | 25.57 | 3,653 |
| Round-robin | 7/10 | 1 | 64 | 7.94 | 1,134 |
| Balanced | 7/10 | 2 | 94 | 8.44 | 1,206 |
| Balanced with graphs | 7/10 | 2 | 94 | 8.92 | 1,274 |

Switching placement changed generation on the Python question. The default produced a short incorrect answer. Balanced used the entire output limit on that question. All runs also exhausted the limit on the JSON task and missed the time calculation. Q8 activation rounding and different accumulation orders can affect later token choices even with the same expert count and sampling policy. This small suite is a regression check. It gives limited information about model quality on other tasks.

## Short completion

The prompt `public static int Add(int a, int b)` tokenizes to ten positions. We generated twelve greedy tokens and measured eleven post-first-token steps. Every row produced the same trimmed continuation. Switchyard uses Q8 activations, a 32-position prompt batch, one warm-up and the median of three timed requests. Raw benchmarks here enable profiling. Prefill excludes the first vocabulary projection. The default placement put 1,940 of 6,144 experts on device, using 6,143.92 MiB of weights and 3.27 MiB of device workspace.

| Engine | Prefill ms | Decode tokens/s | Total ms | Kernels per decode step |
| --- | ---: | ---: | ---: | ---: |
| Prior CPU | 816.8 | 8.24 | 2,160 | — |
| Current CPU | 298.3 | 14.75 | 1,054 | — |
| llama.cpp CPU | 217.2 | 14.82 | — | — |
| Prior CPU + CUDA | 598.8 | 10.74 | 1,626 | ~954 |
| Round-robin | 178.0 | 22.90 | 660 | 375.1 |
| Round-robin with graphs | 175.2 | 21.91 | 680 | 375.1 |
| Contiguous with graphs | 191.4 | 21.93 | 695 | 271.9 |
| Frequency with graphs | 139.6 | 27.14 | 550 | 389.7 |
| Balanced with graphs | 133.0 | 28.52 | 530 | 390.1 |
| Balanced | 122.7 | 28.61 | 506 | 390.1 |
| Adaptive, seeded, with graphs | 112.8 | 27.37 | 532 | 395.3 |
| llama.cpp CUDA | 468.1 | 23.76 | — | — |

The prior hybrid count subtracts a one-token completion from the twelve-token run and divides by 44 additional steps including warm-up. The other counts exclude warm-up, prefill and first-token sampling. In the adaptive run, the scheduler replaced 32 experts after each request including warm-up, moving 128 experts across the four requests. This row was remeasured on the [packaged build](https://github.com/gregbuehler/switchyard/commit/5bba005b87e6b06b953a880ecc005a5f3da40e7e), which waits for each replacement upload to finish before publishing it. The scheduler saw the benchmark prompt repeatedly. Its result should not be used as an estimate for a cold, unseen request.

GPU assignment coverage rose from 29.8% with round-robin to 69.9% with balanced placement across the four requests. A CPU trace of the evaluation prompt predicted 70.0% for balanced. The calibration and evaluation prompts are both short C# fragments. The same trace covered only 44.5% on the number sequence below. Lower launch counts alone were a poor predictor of speed. Contiguous placement used the fewest kernels and had fewer mixed layers available for concurrent CPU and GPU work.

## Longer decode

We used `1, 2, 3, 4, 5, 6, 7,` to avoid early EOS. The 20-token prompt and 65 generated tokens give 64 measured steps. These are three-run medians with the same budget as the short test.

| Engine | Prefill ms | Decode tokens/s |
| --- | ---: | ---: |
| Prior CPU + CUDA | 1,004.7 | 9.91 |
| Round-robin | 279.2 | 22.37 |
| Balanced | 233.4 | 24.51 |
| llama.cpp CUDA | 599.1 | 31.22 |

One additional 257-token run at 512 context on the peer yielded identical trimmed texts. Switchyard round-robin measured 22.25 tokens/s against 32.39 for llama.cpp CUDA. Switchyard's four 64-step windows measured 22.90, 22.72, 22.06 and 21.40 tokens/s. Attention rose from 2.22 to 3.39 ms/step. Feed-forward work was still the largest component at 26–27 ms/step. This repetitive prompt measures sustained execution and has little value for judging answer quality.

## What changed

- The [AVX2 kernels](../../architecture/k-quants.md) unpack K-quant blocks into registers and reuse signed activation sums. An isolated experiment interleaved two rows at a time across superblocks. Timings depended on JIT tier and showed no consistent benefit. The shipped kernels keep the original GGUF row layout.
- [Expert scheduling](../../architecture/moe.md#cpu-expert-scheduling) prepares each input once and distributes rows or whole groups across persistent workers. Prefill groups positions by expert, including small groups that cannot fill a four-position SIMD batch.
- The [CUDA backend](../../guides/cuda.md#profiling-and-graphs) combines QKV, groups expert assignments by layer, fuses gate and up with activation, and reduces fully resident groups on the GPU. Mixed groups retain the CPU rank order. Kernel counts include kernels inside graphs. Graphs are opt-in because the measured gain varied.
- [Placement policies](../../guides/placement.md) change residency while keeping all eight router selections. Static traces and request-boundary swaps are optional. No changes to context length, expert count or layer count were needed.

## Service check

The Windows build served the same GGUF with balanced placement, the calibration trace below, CUDA Graphs, a 32 MiB prompt cache and monitoring. A local Chat Completions client sent `Reply with OK.` twice and followed with `Now reply with YES.` using the previous answer in the history. All three responses contained the requested word. The repeat and follow-up each reused twelve positions. Status showed one miss, two hits and 391 graph replays. The service used an ephemeral loopback port.

## Reproduction

```sh
model=models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf
prompt='public static int Add(int a, int b)'
training='public static IEnumerable<int> EvenNumbers(int max) {'
switchyard bench "$model" "$training" --threads 8 --activations q8 --cuda-mib 6144 \
  --runs 1 --max-tokens 41 --profile --save-routes train.json
switchyard bench "$model" "$prompt" --threads 8 --activations q8 --runs 3 \
  --max-tokens 12 --profile --save-routes eval.json
switchyard plan "$model" --cuda-mib 6144 --cuda-placement balanced \
  --cuda-routes train.json --eval-routes eval.json
switchyard bench "$model" "$prompt" --threads 8 --activations q8 --cuda-mib 6144 \
  --runs 3 --max-tokens 12 --profile --cuda-placement balanced --cuda-routes train.json
switchyard bench "$model" --tasks tests/qwen-answers.json --effort none --temperature 0 \
  --threads 8 --activations q8 --cuda-mib 6144 --max-tokens 32 --report answers.json
```

Omit the placement and calibration arguments for round-robin. Add `--cuda-graphs` to compare replay. Use fresh filenames for reports and traces. For the sequence workload substitute the number prompt and set `--max-tokens 65`. The single longer check used `--runs 1 --max-tokens 257`.

We ran the [llama.cpp b13729](https://github.com/ggml-org/llama.cpp/releases/tag/b13729) Windows CUDA 13.5 binary in three fresh processes, with the last 15 layers' experts on CUDA and 33 layers' experts on CPU. Its verbose load log reported 6,142.11 MiB in CUDA model buffers plus separate KV and compute buffers. Its CPU comparison uses the [earlier CPU build](../cuda-windows.md#full-model-on-windows). The peer reports prompt evaluation and decode separately and excludes sampling. Switchyard times the full decode loop including sampling. Placement, KV location, activation quantization and timing boundaries differ. The comparison tests one explicit peer configuration.

```sh
llama-completion -m "$model" --offline -c 256 --no-conversation --no-display-prompt \
  --temp 0 -ctk f32 -ctv f32 --fit off -ngl 99 -ncmoe 33 -t 8 -tb 8 -n 12 -p "$prompt"
```
