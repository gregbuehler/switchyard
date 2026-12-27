# Sustained MoE decode

These measurements cover the introduction of rolling placement in `12db891`. See the [CUDA follow-up](cuda-decode.md) for the same workloads after optimizing projection kernels and driver synchronization.

[Rolling expert placement](placement.md#rolling-placement-for-long-responses) trades transfers early in a response for less CPU work as generation proceeds. On this C# completion, the GPU share of expert selections grew from 44% in the first 64 decode steps to 73% in the last 64 without a calibration file. Feed-forward time fell by 4.5 ms per step even as the cost of attention grew. The policy is opt-in.

## Same completion, different placement

We used the [pinned Qwen3-Coder-30B-A3B-Instruct Q4_K_M](plan.md#reference-artifacts) on a Windows Ryzen 7 5800X3D and an RTX 3080. All Switchyard runs used eight CPU threads, Q8 activations, FP32 KV, greedy sampling, a 6,144 MiB GPU weight cap and no CUDA graphs or prompt reuse. The full model stayed in host memory. CUDA held 6,143.92 MiB of weights including 1,940 complete experts. This cap excludes scratch space and the CUDA context. Choose a budget for the target device.

The raw C# prefix below took 37 prompt tokens. We requested 257 generated tokens, giving 256 timed intervals after the first token. Each process ran one measured completion. Switchyard's raw benchmark warms up first with the initial placement and disables rolling exchanges during that pass. The seed came from [a separate 41-token C# iterator completion](moe-performance.md), collected before this experiment. It may favor similar code prompts.

| Engine or policy | Runs | First token ms | Decode tokens/s | Range | p95 gap ms | Total s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous round-robin (`5bba005`) | 1 | 546 | 22.19 | — | 48.1 | 12.08 |
| Round-robin | 3 | 536 | 22.75 | 22.54–22.81 | 46.6 | 11.79 |
| Rolling, no trace | 3 | 531 | 25.92 | 25.50–26.05 | 43.7 | 10.43 |
| Balanced, with trace | 1 | 394 | 26.83 | — | 40.6 | 9.94 |
| Rolling, with trace | 3 | 400 | 27.31 | 27.24–27.52 | 40.2 | 9.77 |
| llama.cpp CUDA | 3 | — | 29.95 | 29.83–30.32 | — | — |

Each column gives the median across fresh processes, including the median of each run's p95 gap. Total time includes prefill and generation and excludes model loading and warm-up. The two single-run rows are context for the repeated comparisons. Current Switchyard uses SIMD for Qwen rotary embeddings, normalization, residual sums, parts of softmax and combining expert outputs.

Rolling gained 14% over current round-robin without a trace and 20% with one. Seeded rolling reached 91% of the peer's decode rate. It finished in 9.77 seconds, about two seconds earlier than current round-robin. The gap between seeded rolling and the single balanced result is small. Recheck it on the intended workload before paying for transfers.

Separate direct runs of each current Switchyard policy in the table produced the same 1,031 characters as llama.cpp after normalizing line endings and trimming outer whitespace. In both repeat trials of each configuration with three Switchyard runs, all 257 measured token IDs also matched that process's warm-up. These checks cover one completion. Placement can affect rounding, output length and correctness on other prompts. See [time per correct answer](moe-performance.md#time-per-correct-answer) for shorter tasks.

## Where the time goes

One unseeded rolling run, with all durations in milliseconds. GPU share counts selected experts, including repeats across tokens. Uploads include every host-to-device transfer in each window. The placement column includes ranking and copying weights. The p95 and maximum columns measure wall time between consecutive tokens.

| Decode steps | Tokens/s | GPU share | Swaps | Upload MiB | Placement/step | Attention/step | FFN/step | p95 | Max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1–64 | 24.29 | 43.9% | 392 | 1,089 | 2.50 | 1.89 | 22.27 | 44.4 | 51.0 |
| 65–128 | 26.00 | 60.5% | 494 | 1,348 | 2.98 | 2.33 | 18.91 | 42.6 | 43.3 |
| 129–192 | 26.85 | 71.0% | 305 | 870 | 1.85 | 3.05 | 17.97 | 42.2 | 43.5 |
| 193–256 | 27.25 | 72.9% | 127 | 419 | 0.77 | 3.55 | 17.73 | 39.5 | 40.6 |

The 1,318 exchanges moved about 3.26 GiB of expert weights during this completion. A preliminary threshold of three score points moved 1,781 experts. Requiring five reduced exchanges by 26%. The seeded run moved 1,005 experts, about 2.48 GiB. Static balanced placement avoids that traffic and is a useful comparison when a representative trace is available.

In the final unseeded window, attention projections still cost 12.74 ms per step and the vocabulary projection cost 1.82 ms. The CPU spent 3.71 ms submitting expert work and 3.80 ms waiting for the GPU. Those times are already inside the feed-forward measurement. The default round-robin run finished at 22.07 tokens/s with 29.3% GPU share and 26.67 ms of feed-forward work per step.

A second prompt, `1, 2, 3, 4, 5, 6, 7,`, ran for 512 decode steps at 26.74 tokens/s with unseeded rolling. GPU share reached 94.7% in the last 64 steps, with 9.98 ms per step spent waiting for GPU experts. Attention rose from 1.96 to 5.56 ms per step. This repetitive workload diverged from the peer's text around 100. Use it to stress reuse and KV growth. The C# comparison above controls for output.

## Reproduce

Run each command in a fresh process. The training command needs an unused output filename. For the baseline, omit `--cuda-placement` and `--cuda-routes`. To test static balanced placement, supply the trace and use `--cuda-placement balanced`.

```sh
model=models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf
prompt='// Implement bubble sort, insertion sort, quicksort and merge sort in C#.
public static class SortingAlgorithms
{
    public static void BubbleSort(int[] array)
    {'
training='public static IEnumerable<int> EvenNumbers(int max) {'
switchyard bench "$model" "$training" --threads 8 --activations q8 --cuda-mib 6144 \
  --runs 1 --max-tokens 41 --profile --save-routes train.json
switchyard bench "$model" "$prompt" --threads 8 --activations q8 --cuda-mib 6144 \
  --runs 1 --max-tokens 257 --profile --cuda-placement rolling
switchyard bench "$model" "$prompt" --threads 8 --activations q8 --cuda-mib 6144 \
  --runs 1 --max-tokens 257 --profile --cuda-placement rolling --cuda-routes train.json
llama-completion -m "$model" --offline -c 1024 --no-conversation --no-display-prompt \
  --temp 0 -ctk f32 -ctv f32 --fit off -ngl 99 -ncmoe 33 -t 8 -tb 8 -n 257 -p "$prompt"
```

The [llama.cpp b13729](https://github.com/ggml-org/llama.cpp/releases/tag/b13729) CUDA 13.5 configuration uses CPU experts in the first 33 layers and CUDA experts in the last 15. The [same split](moe-performance.md) used 6,142.11 MiB of CUDA model buffers. KV location, activation quantization and timing boundaries differ. llama.cpp reports evaluation time excluding sampling. Switchyard includes sampling, placement and profiling overhead in decode time. Test without profiling when measuring service latency.
