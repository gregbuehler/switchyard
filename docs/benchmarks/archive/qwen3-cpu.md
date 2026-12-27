# Qwen3-0.6B CPU baseline

> **Historical measurements.** See the [benchmark index](../README.md) for current checks and the [CLI reference](../../guides/cli.md) for available options.

This historical layer comparison used the expanded FP32 runner at [f7d7df0](https://github.com/gregbuehler/switchyard/commit/f7d7df04da5ebe971ec121af7056b7c52070e6ed). See the [packed CPU comparison](cpu-comparison.md) for the current kernels and llama.cpp measurements.

The original 28-layer schedule decoded **5.35 tokens/s**. Skipping layer 2 produced a repetitive continuation and no change in median decode rate. Skipping layer 13 was fastest on this prompt, but changed the continuation. Both loops cost extra time. A single prompt cannot establish task quality or a preferred layer schedule.

## Setup

- Apple M1 Pro, 16 GiB unified memory, macOS 26.6.2, arm64 .NET 10.0.6 Release. One CPU inference thread, no GPU. Each process expanded [Qwen3-0.6B Q8_0](../methodology.md#reference-artifacts) to FP32.
- Raw prompt `Once upon a time`, token IDs `12522 5193 264 882`, greedy decoding, 24 generated tokens. Each variant used the same prompt and generated its own continuation. No chat template or shared prefix cache.
- One process per configuration, in table order. One warm-up followed by five measured runs. The load and warm-up times are excluded. The full model's continuation matched llama.cpp `a730967` on the same GGUF. [Test cases](../../../tests/Switchyard.Tests/QwenTests.cs)
- [Run the benchmark](../../guides/examples.md#benchmark-qwen3-06b) with no layer flags, then with `--skip-layers 2`, `--loop-layers 2-3`, `--skip-layers 13` and `--loop-layers 13-14`. The loop uses two damped passes with first-pass KV. The second pair tests the middle of this model's stack.

## Results

First-token latency includes tokenization, session allocation, prefill, and the first sample. Decode rate divides the remaining 23 tokens by time from first to last sample. The first three measurements are independent medians. The p95 gap pools 115 inter-token intervals per configuration.

| Schedule | First token (ms) | Decode (tokens/s) | Total (ms) | p95 gap (ms) |
| --- | ---: | ---: | ---: | ---: |
| Original | 606.8 | 5.35 | 5026.7 | 208.8 |
| Skip 2 | 641.4 | 5.35 | 4940.0 | 233.3 |
| Loop 2–3 | 641.2 | 5.02 | 5219.7 | 203.8 |
| Skip 13 | 583.5 | 5.48 | 4786.5 | 187.4 |
| Loop 13–14 | 644.8 | 5.04 | 5204.0 | 206.5 |

## Generated text

Each row continues `Once upon a time`, with outer whitespace trimmed for display. Looping layers 13–14 produced the same first 18 tokens as the original before diverging.

| Schedule | Warm-up continuation |
| --- | --- |
| Original | `, there were 3000 people in a town. The number of people who are in the town is` |
| Skip 2 | `upon day upon day upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon upon` |
| Loop 2–3 | `, there were 1000 people in a village. Each person has a certain number of children, and each` |
| Skip 13 | `, there were 100 people who were born on the same day. Each person had a unique birthday. What` |
| Loop 13–14 | `, there were 3000 people in a town. The number of people who were born in the same town` |

## Individual runs

| Schedule | Run | First token (ms) | Decode (tokens/s) | Total (ms) |
| --- | ---: | ---: | ---: | ---: |
| Original | 1 | 609.3 | 5.21 | 5026.7 |
| Original | 2 | 604.4 | 5.35 | 4905.4 |
| Original | 3 | 606.8 | 5.35 | 4902.0 |
| Original | 4 | 602.3 | 5.14 | 5078.4 |
| Original | 5 | 829.6 | 5.36 | 5116.9 |
| Skip 2 | 1 | 702.0 | 5.09 | 5221.0 |
| Skip 2 | 2 | 571.7 | 5.42 | 4817.5 |
| Skip 2 | 3 | 641.4 | 5.35 | 4940.0 |
| Skip 2 | 4 | 660.9 | 5.00 | 5259.8 |
| Skip 2 | 5 | 578.9 | 5.48 | 4772.9 |
| Loop 2–3 | 1 | 641.7 | 5.06 | 5190.5 |
| Loop 2–3 | 2 | 641.2 | 5.06 | 5188.5 |
| Loop 2–3 | 3 | 640.5 | 5.02 | 5219.7 |
| Loop 2–3 | 4 | 639.3 | 5.01 | 5230.3 |
| Loop 2–3 | 5 | 644.1 | 4.98 | 5266.7 |
| Skip 13 | 1 | 580.4 | 5.47 | 4786.5 |
| Skip 13 | 2 | 591.5 | 5.48 | 4789.2 |
| Skip 13 | 3 | 583.5 | 5.49 | 4776.5 |
| Skip 13 | 4 | 581.6 | 5.48 | 4782.4 |
| Skip 13 | 5 | 585.6 | 5.36 | 4879.2 |
| Loop 13–14 | 1 | 644.8 | 4.98 | 5264.2 |
| Loop 13–14 | 2 | 641.8 | 5.05 | 5193.9 |
| Loop 13–14 | 3 | 644.9 | 4.85 | 5391.2 |
| Loop 13–14 | 4 | 641.7 | 5.04 | 5204.0 |
| Loop 13–14 | 5 | 646.5 | 5.06 | 5194.5 |
