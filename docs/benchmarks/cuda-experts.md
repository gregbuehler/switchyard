# GPU experts and greedy verification

## Adaptive prefill

[Adaptive prefill](../guides/cuda.md#adaptive-prefill) reduced time to first token on a Q4_K_M prompt with identical output IDs. It also reduced traffic on two longer Q6_K requests, where all three configurations generated different answers. These are separate experiments on a Ryzen 7 5800X3D and RTX 3080 running Windows x64 and .NET 10 Release. Each used eight CPU threads, Q8 activations, FP32 KV, batches of 512 and a 7,168 MiB combined CUDA budget. Timings exclude model load.

### Matched Q4_K_M output

For [Qwen3-Coder 30B A3B Q4_K_M](cuda-windows.md#full-model-on-windows), adaptive scheduling cut **13.5%** off the fixed policy's median wait for the first token and **49.0%** off the wait without uploads. It sent **56.3%** fewer expert bytes than the fixed policy. The comparison covers prompt evaluation. Just 47 decode steps per request give little evidence about sustained generation.

| Temporary expert policy | Resident experts | Uploads per request | GiB per request | First token | Prefill tokens/s | Decode tokens/s | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Off | 2,186 | 0 | 0 | 21.19 s | 64.9 | 27.78 | 22.89 s |
| Fixed, 128 MiB | 2,135 | 3,980 | 9.84 | 12.48 s | 110.2 | 33.33 | 13.89 s |
| Adaptive, 128 MiB | 2,135 | 1,738 | 4.30 | 10.80 s | 127.4 | 32.84 | 12.23 s |

The same binary ran adaptive, fixed and off in separate processes. Each process ran one warm-up and two timed requests on the same 1,375-token prompt without cache reuse. Times and rates are medians. Upload counts and bytes are averages including warm-up. Adaptive calibration took 514 ms once at load. All nine requests produced the same 48 greedy token IDs with SHA-256 `e68b86c28557f117075c82fe7d9c0f15c1d68b620eaa0a9ab36dcc9ac385abc0`. The answer included incorrect job numbers.

To reproduce, define [the timing probe](#reproduce-the-timing-probe) below and run these three variants.

```sh
run_expert_probe --batch-size 512 --cuda-graphs --cuda-routing --cuda-prefill-mib 128 --cuda-prefill-adaptive
run_expert_probe --batch-size 512 --cuda-graphs --cuda-routing --cuda-prefill-mib 128
run_expert_probe --batch-size 512 --cuda-graphs --cuda-routing
```

### Scored Q4_K_M tasks

The [24 tasks with a shared prefix](cuda-attention.md#reproduce-the-scored-comparison) exercised a 1,071-token cold prompt followed by requests with cache reuse. All three policies passed the same 16 tasks, with three additional formatting misses and one truncation each. On task 19 adaptive generated 18 tokens and both controls generated 16. All three got it wrong. All other recorded per-task fields apart from timing matched. The reports omit the actual token IDs.

| Policy | First answer on cold task | Total for 24 tasks | Generated tokens | GiB uploaded | Strict passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 17.07 s | 36.09 s | 212 | 0 | 16 |
| Fixed | 10.06 s | 28.23 s | 212 | 13.24 | 16 |
| Adaptive | 8.36 s | 26.71 s | 214 | 7.79 | 16 |

Run one process per row with the generated task file and the Q4_K_M model from the timing probe. We used one build for all three rows, in order adaptive, fixed, off. We discarded an off run that overlapped a service restart and repeated it in isolation. These are single suite timings.

```sh
check_expert_answers() {
  name=$1
  shift
  switchyard bench "$model" --threads 8 --activations q8 --temperature 0 --effort none \
    --max-tokens 64 --tasks "$out/attention-quality.json" --report "$out/$name.json" \
    --prompt-cache 4096 --batch-size 512 --cuda-mib 7168 --cuda-kv 6144 \
    --cuda-placement contiguous --cuda-graphs --cuda-routing "$@"
}
check_expert_answers adaptive --cuda-prefill-mib 128 --cuda-prefill-adaptive
check_expert_answers fixed --cuda-prefill-mib 128
check_expert_answers off
switchyard compare "$out/off.json" "$out/adaptive.json"
switchyard compare "$out/fixed.json" "$out/adaptive.json"
```

### Long requests with rolling placement

We followed the [4K protocol](coder-longform.md#reproduce-the-cuda-comparison) on Qwen3-Coder 30B A3B Q6_K, changing the batch size to 512 for all three services. Each started fresh and received the presentation request first (4,117 tokens), then poker (4,102 tokens), with prompt caching off. The two controls used the preceding build. The adaptive build added `--cuda-prefill-adaptive` to the fixed policy's `--cuda-prefill-mib 128`. Neither graphs nor device routing were enabled.

| Policy | GiB uploaded across both | Presentation first visible | Poker first visible | Presentation tokens / total | Poker tokens / total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 0 | 31.82 s | 23.94 s | 622 / 47.74 s | 1,981 / 82.25 s |
| Fixed | 86.38 | 32.32 s | 31.88 s | 699 / 50.11 s | 1,772 / 83.96 s |
| Adaptive | 18.22 | 23.27 s | 22.38 s | 643 / 40.56 s | 1,790 / 75.78 s |

Adaptive prefill transferred **78.9% fewer expert bytes** than fixed. Summed wait for first visible text fell from 64.20 s with fixed uploads and 55.75 s without uploads to 45.65 s. Each slot reservation displaced 35 permanent experts. After 290 ms of calibration the scheduler made 5,054 uploads and reused 3,554 slots for another 596,516 assignments.

One run per task and different output lengths limit the comparison. The [comparison tool](../../tests/longform/compare.py) excluded every pair from matched speedups. All three games ran in the [WASI sandbox](../../tests/longform/score.py). They scored 15, 15 and 72.5 out of 100 respectively. All missed required cases. Each deck failed automatic checks and still needs human review for a final score. This sample cannot establish a quality trend.

## Does moving more experts help?

The following experiments predate adaptive scheduling and [attention graph replay](cuda-graphs.md). On an RTX 3080 and Ryzen 7 5800X3D, temporary uploads cut median time to first token from **24.79 to 12.14 seconds** for a 1,375-token raw prompt. The two configurations differed only in the reservation for temporary slots. The faster one sent 9.84 GiB of expert weights per request. Its permanent placement held 51 fewer experts. A different prompt, interconnect or placement can change the tradeoff.

These are exploratory timings with [Qwen3-Coder 30B Q4_K_M](cuda-windows.md#full-model-on-windows), Windows x64, .NET 10 Release, eight CPU threads, Q8 activations, FP32 KV and contiguous placement. Each fresh process ran one warm-up and two timed requests without prompt reuse. The 7,168 MiB cap included 384 MiB of device KV. Timings exclude model load. The desktop was downloading another model during the experiment.

| Prompt batch | Graphs | Device routing | Temporary slots | Resident experts | First token | Prefill tokens/s | Decode tokens/s | Total |
| ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | Off | Off | 0 | 2,192 | 22.33 s | 61.6 | 30.60 | 23.87 s |
| 128 | On | Off | 0 | 2,192 | 23.07 s | 59.6 | 30.45 | 24.61 s |
| 512 | On | Off | 0 | 2,192 | 23.35 s | 58.9 | 26.44 | 25.12 s |
| 512 | On | On | 0 | 2,186 | 24.79 s | 55.5 | 25.08 | 26.66 s |
| 512 | On | On | 128 MiB | 2,135 | 12.14 s | 113.3 | 30.84 | 13.67 s |

The five warm-ups printed identical text. Each measured run reproduced its own warm-up's 48 IDs. We did not record a cross-configuration ID hash in this pilot. The build-log answer contained incorrect job numbers. This is a timing probe. Use scored tasks and complete outputs to decide whether to ship a change.

- **Graph replay** reduced expert submission from 1.14–1.19 to 0.67–0.69 ms per decode step with 128-token batches. Waiting consumed much of the savings. The full request did not get faster.
- **Device routing** handled 17 layers per decode step without temporary slots. It added launches for router projection and selection. Its 47-step sample gives no reason to enable it by default.
- **Temporary expert uploads** served 324,422 assignments from 3,980 uploads per request, about 82 uses each. Each batch can reuse different experts. GPU scratch grew from 13.08 MiB at batch 128 to 52.33 MiB at batch 512, outside the cap.
- **Decode rates** varied from 29.15 to 32.52 tokens/s even in the last row. Separate the prefill effect from this noise. The [scheduler](../guides/cuda.md#temporary-expert-uploads) only stages weights during prefill.

### Reproduce the timing probe

```sh
model=models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf
prompt=$(python3 - <<'PYTHON'
rows = [f"Job {i} ran for {(i*13+9)%75} minutes on host {i%7}." for i in range(92)]
print("Review this build log and summarize the longest jobs. " + " ".join(rows) + " Which jobs took the most time?")
PYTHON
)
run_expert_probe() {
  switchyard bench "$model" "$prompt" --threads 8 --activations q8 \
    --cuda-mib 7168 --cuda-kv 2048 --cuda-placement contiguous \
    --max-tokens 48 --runs 2 --profile "$@"
}
run_expert_probe --batch-size 128
run_expert_probe --batch-size 128 --cuda-graphs
run_expert_probe --batch-size 512 --cuda-graphs
run_expert_probe --batch-size 512 --cuda-graphs --cuda-routing
run_expert_probe --batch-size 512 --cuda-graphs --cuda-routing --cuda-prefill-mib 128
```

## Did the optimizations change scored answers?

The [24 scored tasks with a long shared prefix](cuda-attention.md#reproduce-the-scored-comparison) ran on the same machine with the final Windows build. Each comparison held the model, placement policy, prompt and sampling settings fixed. Within each group, all 24 per-task statuses, lengths, cache counts, tool counts and formatting results were identical. These reports do not store the full generated token sequences.

| Model and placement | Batch | Additional settings | First answer on cold task | Total for 24 tasks | Strict passes | Generated tokens |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Q6_K rolling | 128 | None | 9.26 s | 27.70 s | 16 | 297 |
| Q6_K rolling | 128 | Graphs | 9.13 s | 27.73 s | 16 | 297 |
| Q4_K_M contiguous | 512 | Graphs | 20.07 s | 41.48 s | 16 | 212 |
| Q4_K_M contiguous | 512 | Graphs and device routing | 20.44 s | 42.75 s | 16 | 212 |
| Q4_K_M contiguous | 512 | Graphs, device routing and 128 MiB temporary slots | 10.36 s | 30.23 s | 16 | 212 |

All five runs had three more answers with correct content and formatting errors. The two model configurations passed different tasks. Only Q4_K_M passed task 6 and only Q6_K passed task 11. Compare rows within a group. The first request had 1,071 prompt tokens. The remaining requests reused 26,026 positions in total, so the first request accounts for most of the improvement from uploads. These are single suite runs in the order Q6_K graphs, Q6_K control, then the three Q4_K_M rows as listed.

To reproduce, follow the [task generation and Q6_K command](cuda-attention.md#reproduce-the-scored-comparison) with FP32 KV. Toggle `--cuda-graphs`. For Q4_K_M use `--batch-size 512 --cuda-placement contiguous --cuda-graphs`, omit `--cuda-routes`, then add `--cuda-routing` and finally `--cuda-prefill-mib 128`. Keep the 7,168 MiB device cap, 6,144-position device KV, 4,096-position prompt cache and 64-token answer limit. Use a fresh process and report file each time. Compare paired reports with `switchyard compare baseline.json candidate.json`.

## Did the win transfer to long requests?

**No matched speedup on the 4K pair.** We repeated the [ordered FP32 run](cuda-attention.md#end-to-end-checks) with the same Q6_K GGUF, rolling calibration and 7,168 MiB cap. The new build used `--batch-size 512 --cuda-prefill-mib 128` without graphs or GPU routing. The earlier reference used 128-token batches and no slots. The desktop was downloading another GGUF during this follow-up. These are separate runs with different builds.

| Prompt | Configuration | First visible text | Output tokens | Total |
| --- | --- | ---: | ---: | ---: |
| Presentation, 4,117 tokens | Earlier reference | 34.53 s | 622 | 50.82 s |
| Presentation, 4,117 tokens | Temporary slots | 33.10 s | 699 | 51.63 s |
| Poker CLI, 4,102 tokens | Earlier reference | 25.68 s | 1,981 | 85.10 s |
| Poker CLI, 4,102 tokens | Temporary slots | 32.32 s | 1,772 | 87.24 s |

The reservation displaced 35 permanent experts. Across both requests, 23,963 temporary uploads transferred 86.38 GiB and served 2,125,814 assignments. Both answers stopped naturally and differed from the reference. The [comparison tool](../../tests/longform/compare.py) excluded both pairs from speedup calculations. The new deck missed the notes, pacing and framing checks. The game missed its requested QA receipts. Neither passed the automatic screen. We did not execute the game or assign a final slide score.

For a replication, follow the [4K service and client instructions](coder-longform.md#reproduce-the-cuda-comparison) and change only the two flags above. Preserve the request order because rolling placement carries across calls. Record full outputs and compare them before using the timing data.

## Kernel checks

A separate Windows harness ran 60 checks, including the [CUDA projection probes](../../tests/Switchyard.Tests/CudaProbe.cs) with 14 GGUF types and both activation modes, graph replay, mixed residency, cancellation, speculative rollback and fallback beyond the GPU KV window. The [independent Coder reference](../../tests/Switchyard.Tests/CoderTests.cs) matched 8 of 8 greedy choices for both CPU and CUDA attention. Expert overlap was 3,024 of 3,072 selections for CPU and 3,045 for CUDA. These numerical checks cover the pinned Coder model and synthetic matrices. For file-specific support see the [Unsloth metadata audit](../research/unsloth-and-strata.md).

## Can a repeated suffix replace a draft model?

The [lookup verifier](../guides/cli.md#compare-greedy-decoding-with-a-draft) uses a previous matching suffix to propose at most three tokens. A target batch verifies them and supplies one correction or bonus token. Each measured run compares all IDs and the finish reason against ordinary greedy generation. These median times include prefill and generation after a warm-up. The six comparisons matched all 128 output IDs each. Both prompts crossed the 64-position GPU KV window.

| Prompt | Accepted per request | Rounds | Ordinary | Lookup | Ratio of medians |
| --- | ---: | ---: | ---: | ---: | ---: |
| Repeated sentence | 95/95 | 33 | 910.0 ms | 506.3 ms | 1.80× |
| Memory allocation | 52/74 | 76 | 862.9 ms | 676.9 ms | 1.27× |

The complete [Unsloth Qwen3-0.6B UD-Q4_K_XL](../architecture/k-quants.md#verification) file also answered `Paris.` in greedy CUDA chat. Results from a small dense model do not establish the acceptance rate or speed on a larger MoE. Low acceptance can make verification slower.

```sh
model=models/Qwen3-0.6B-UD-Q4_K_XL.gguf
for prompt in \
  "The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick brown" \
  "What are the advantages and disadvantages of using static memory allocation in C?"
do
  switchyard bench "$model" "$prompt" --lookup --cuda-graphs --cuda-kv 64 \
    --threads 8 --activations q8 --temperature 0 --max-tokens 128 --runs 3
done
```
