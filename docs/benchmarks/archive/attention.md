# Paired attention and time to correct answers

> **Historical measurements.** See the [benchmark index](../README.md) for current checks and the [CLI reference](../../guides/cli.md) for available options.

For [Qwen3-0.6B Q8_0](../methodology.md#reference-artifacts) on the M1 Pro, grouping queries increased sustained CPU decode from **74.13 to 106.78 tokens/s** with FP32 history. We also tested how much time the model spent getting a usable answer. The fastest mode met two of ten exact-answer requirements. A larger thinking budget reached five of ten and took almost eight times as long across the suite.

## Sustained decode

Both builds used four CPU threads, Q8 activations, the four-token prompt `Once upon a time` and 513 generated tokens. The first sample follows prefill. Each entry is a median over ten completions. The last two columns cover the last 64 of 512 decode steps. Total time includes prompt work and sampling, with the model already loaded.

| Build | KV | Decode tok/s | Total ms | Final tok/s | Final attention ms/step |
| --- | --- | ---: | ---: | ---: | ---: |
| Previous | FP32 | 74.13 | 6939.10 | 54.94 | 10.273 |
| Paired | FP32 | 106.78 | 4826.15 | 99.37 | 1.824 |
| Previous | FP16 | 58.88 | 8728.05 | 41.04 | 16.565 |
| Paired | FP16 | 94.93 | 5429.10 | 78.42 | 4.509 |

The [KV cache](../../../src/Switchyard/Runtime/KvCache.cs) now keeps successive entries of a head together. Previously those reads were 4 KiB apart for FP32 on this model. The [attention loop](../../../src/Switchyard/Runtime/Attention.cs) shares four keys and four values between two query heads, including the work to widen past FP16 entries. It uses independent dot products and adds values in time order. The final zero to three past positions and the current token use the individual vector operations. Each worker holds up to four head vectors of scratch and two score arrays. The number of stored KV entries is unchanged.

Two series reversed the build order. Each process ran a warm-up and five timed completions. FP32 history reached 106.71 and 107.16 tokens/s on the paired build versus 74.08 and 74.20 previously. With FP16 history the paired series medians were 88.79 and 95.37. [All 40 timings](attention.csv) include eight decode windows per completion. The p95 gap appears on the first row of each series for that configuration.

**Numerical checks.** Across builds we compared SHA-256 digests of the entire FP32 logit stream for each configuration. They matched for both cache precisions on the 513-token workload, for 65 tokens with FP32 activations and three threads, and for 27 tokens with Q8 activations, six threads and `--loop-layers 2-3`. [Tests](../../../tests/Switchyard.Tests/KvCacheTests.cs) also compare paired queries against individual ones across tile boundaries. FP16 and FP32 can still give different answers from one another.

## Time and tokens per correct answer

The [ten tasks](../../../tests/qwen-answers.json) ask for specific short answers to extraction, classification, code and arithmetic questions. Each mode gets the same user text once per configuration. [The benchmark](../../../src/Switchyard/Benchmarks/AnswerBenchmark.cs) alternates which mode goes first. It times rendering through the final sample, including prefill and all generated tokens. It excludes model load, a short warm-up in each mode and scoring. The first-answer timestamp is the first nonblank text outside a leading thinking block. The benchmark does not store that block.

| Activations | Thinking | Cap | Correct | Truncated | Generated | Suite seconds | Seconds/correct | Generated/correct |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Q8 | Off | 256 | 2/10 | 0 | 344 | 5.93 | 2.97 | 172.0 |
| Q8 | On | 256 | 3/10 | 7 | 2287 | 23.44 | 7.81 | 762.3 |
| Q8 | Off | 1024 | 2/10 | 0 | 344 | 5.97 | 2.99 | 172.0 |
| Q8 | On | 1024 | 5/10 | 1 | 4559 | 46.86 | 9.37 | 911.8 |
| FP32 | Off | 256 | 2/10 | 0 | 346 | 9.90 | 4.95 | 173.0 |
| FP32 | On | 256 | 3/10 | 7 | 2257 | 39.18 | 13.06 | 752.3 |

[All 60 attempts](qwen-answers.csv) include prompt, generated and thinking counts. An attempt must finish and match the expected string exactly after trimming outside whitespace. Extra explanations can fail the format requirement even when they contain the right number. Divide the full cost of every attempt, including failures, by the number of correct answers. If no attempt passes, the ratio is undefined. Always read cost alongside pass count.

- **Ticket extraction.** With Q8 and a cap of 1,024 both modes passed. Direct mode used six generated tokens and 0.37 s. Thinking mode used 229 and 2.37 s.
- **Queue simulation.** Direct mode failed in 0.29 s. Thinking mode ran out of tokens at 256. With the larger cap it passed in 3.81 s using 373 generated tokens.
- **Budget tradeoff.** At 1,024 the two additional successes over the 256-token thinking run were the queue and server-throughput tasks. Raising the cap cost about 23.4 seconds across ten requests. Only the 1,024-token thinking run reached five successes. No tested configuration exceeded five.

This is a small diagnostic for **greedy decoding**. [Qwen recommends sampling for thinking](https://huggingface.co/Qwen/Qwen3-0.6B) because greedy generation can repeat or degrade. These prompts cannot establish the best policy for other tasks or models. Use representative held-out tasks with a clear acceptance check before choosing a default. See the [benchmark protocol](../methodology.md#benchmark-protocol).

## Reproduce

Use the [model download and CLI shortcut](../../guides/examples.md#benchmark-qwen3-06b). The reference is [20aa0cc](https://github.com/gregbuehler/switchyard/commit/20aa0cc62759081e3e0b2bf8ed9c1b5606e53821), the paired code is [af80b41](https://github.com/gregbuehler/switchyard/commit/af80b412a45061bfdfb88a7fdd5582ac64037162) and task scoring is in [e696560](https://github.com/gregbuehler/switchyard/commit/e696560755815d0534dc412794eb017b3b9a2ec9). The host ran native arm64 .NET 10.0.6, SDK 10.0.106, Release, macOS 26.6.2, M1 Pro with 16 GiB unified memory. The GPU was idle from Switchyard's perspective. No CPU pinning or filesystem cache controls.

```sh
for kv in f32 f16; do
  switchyard bench --threads 4 --activations q8 --kv-cache "$kv" --max-tokens 513 --profile
done

for mode in q8 f32; do
  switchyard bench --threads 4 --activations "$mode" --tasks tests/qwen-answers.json --temperature 0 --max-tokens 256
done
switchyard bench --threads 4 --activations q8 --tasks tests/qwen-answers.json --temperature 0 --max-tokens 1024
```

The [Qwen3 adapter](../../../src/Switchyard/Models/Qwen/QwenTurn.cs) follows the no-tools branch of the [Qwen3 template](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/tokenizer_config.json). The off mode inserts an empty block in the prompt, which adds four prompt tokens per case. Generated thinking tokens include the delimiters. The completion count includes all samples, including the end token when emitted. The untemplated local CLI accepts raw prompts. The HTTP host now applies the chat adapter automatically.
