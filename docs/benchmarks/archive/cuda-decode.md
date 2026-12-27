# Faster CUDA decode for partially resident MoE models

> **Historical measurements.** See the [benchmark index](../README.md) for current checks and the [CLI reference](../../guides/cli.md) for available options.

The largest improvement came on responses that reuse GPU experts. With a separate routing trace, Switchyard generated the same C# completion as llama.cpp in this test. The default round-robin placement still trails this peer on the same workload. Rolling stays opt-in.

## Measured performance

We repeated the [sustained decode experiment](sustained-moe.md#reproduce) on Windows with an RTX 3080, Ryzen 7 5800X3D and the [pinned Qwen3-Coder-30B-A3B-Instruct Q4_K_M](../methodology.md#reference-artifacts). The test used eight threads, 37 raw C# prompt tokens and 257 greedy output tokens for 256 decode intervals. Switchyard used Q8 activations, FP32 KV, `--cuda-mib 6144`, `--runs 1 --profile`, no prompt reuse and no graphs. Each trial launched a fresh process. The seed is a separate 41-token C# iterator workload.

| Placement | Trials | Tokens/s | Range | p95 gap ms | Total s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous round-robin | 1 | 22.77 | — | 46.9 | 11.79 |
| Round-robin | 1 | 26.05 | — | 42.8 | 10.40 |
| Previous rolling | 1 | 26.26 | — | 42.6 | 10.28 |
| Rolling | 3 | 35.78 | 35.52–36.37 | 36.8 | 7.75 |
| Previous rolling with trace | 1 | 27.14 | — | 40.3 | 9.82 |
| Rolling with trace | 3 | 40.51 | 39.53–41.12 | 30.1 | 6.71 |
| llama.cpp CUDA | 3 | 30.16 | 30.15–30.20 | — | — |

Previous rows are fresh checks of `12db891`. The [original three-trial medians](sustained-moe.md#same-completion-different-placement) were 25.92 and 27.31 tokens/s for rolling without and with the trace. Repeated rows use separate medians for throughput, p95 gap and total time. Switchyard's total includes prompt processing and sampling, excluding model load and warm-up.

The [llama.cpp b13729](https://github.com/ggml-org/llama.cpp/releases/tag/b13729) Windows CUDA 13.5 peer used `-ngl 99 -ncmoe 33 --fit off -c 1024` with FP32 KV, about 6,142 MiB of device weights and the [same command as before](sustained-moe.md#reproduce). Its evaluation rate excludes sampling. This is one split on one machine. KV location, activation quantization and timing boundaries differ.

Direct runs of seeded rolling and the peer matched after normalizing line endings and trimming outer whitespace. All measured Switchyard C# runs matched their own warm-up IDs. A second prompt, `1, 2, 3, 4, 5, 6, 7,`, measured **26.75 → 47.18 tokens/s** over 512 decode steps with unseeded rolling. Both builds diverged from their static warm-up at token 371. The two actual rolling completions matched one another after the same normalization. The sequence tests repeated expert use and growing KV, so keep it separate from peer comparisons.

## Short answers

The [ten scored prompts](../../../tests/qwen-answers.json) used default round-robin with a 32-token cap, no prompt reuse and profiling disabled. Both versions got the same seven correct, got the same two wrong and truncated the same one. They generated 64 tokens each. In one pass per build, total time fell from 7.64 to 7.00 seconds and time per correct answer fell from 1,092 to 999 ms, including failed attempts. These short requests do not exercise rolling exchanges.

```sh
switchyard bench "$model" --tasks tests/qwen-answers.json --effort none --temperature 0 \
  --threads 8 --activations q8 --cuda-mib 6144 --max-tokens 32 --report answers.json
```

## Reading the profile

These are wall-clock milliseconds per token in the last 64 decode steps of the first seeded C# run and the unseeded counting run. GPU assignment shares stayed at 73.7% and 94.7%, respectively, across versions.

| Component | C# before | C# after | Counting before | Counting after |
| --- | ---: | ---: | ---: | ---: |
| Attention projections and head transforms | 12.70 | 6.27 | 13.01 | 6.35 |
| Attention and KV | 3.43 | 2.67 | 5.40 | 5.10 |
| Feed-forward total | 17.59 | 13.45 | 17.43 | 8.69 |
| Expert wait within feed-forward | 3.78 | 0.63 | 9.95 | 2.06 |
| Vocabulary projection | 1.76 | 0.67 | 1.85 | 0.66 |

- `Projection` counts CPU waits after CUDA projection groups. Each token still requires 48 QKV groups, 48 attention outputs and one vocabulary head. The first C# run spent 2.98 ms submitting and 3.21 ms waiting for those 97 groups in the last window. QKV accounted for 1.53 ms of that wait. Submission starts after copying inputs into the pinned host buffer. Waiting ends before copying results into managed arrays.
- `Window` measures expert submissions and waits separately. Those times are inside feed-forward wall time. Likewise, projection times are already part of the layer or vocabulary measurements. Avoid adding them twice.
- Faster single-token kernels reduced the wait. The [new transfer path](../../guides/cuda.md#small-inputs-and-expert-uploads) stages small mapped inputs and can round them in the same launch. Replacing experts now orders copies through a CUDA event. No individual speedup is attributed to the event alone.
- `--profile` adds timing overhead. Retest ordinary service latency and time per correct answer on representative requests before choosing a placement.
