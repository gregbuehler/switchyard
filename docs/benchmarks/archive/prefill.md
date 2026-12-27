# Prompt processing and cache reuse

> **Historical measurements.** See the [benchmark index](../README.md) for current checks and the [CLI reference](../../guides/cli.md) for available options.

**December 27, 2026.** On [Qwen3-0.6B Q8_0](../methodology.md#reference-artifacts), batching 32 positions increased fresh prompt throughput by **2.9× on the M1 Pro** and **2.5× on the Ryzen 7 5800X3D**. The remaining gap with llama.cpp was largest on fresh prompts. Reusing a prefix also helped when the last user message changed.

## CPU prefill

Median of five measured runs after one warm-up. Both hosts used .NET 10 Release, four threads, packed weights, Q8 activations and FP32 KV. The prompt was 128 repetitions of the five characters ` once`, including the leading space. Each run generated 16 tokens.

| Host | Batch | Positions evaluated | Reused | Prefill ms | Fresh tokens/s | First token ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M1 Pro, macOS, NEON | 1 | 128 | 0 | 763.4 | 167.7 | 768.3 |
| M1 Pro | 32 | 128 | 0 | 260.9 | 490.6 | 265.0 |
| M1 Pro | 32 | 0 | 128 | 3.0 | — | 5.4 |
| 5800X3D, Windows, AVX2 | 1 | 128 | 0 | 1495.0 | 85.6 | 1499.2 |
| 5800X3D | 32 | 128 | 0 | 594.3 | 215.4 | 599.0 |
| 5800X3D | 32 | 0 | 128 | 10.6 | — | 14.9 |

```sh
model=models/Qwen3-0.6B-Q8_0.gguf
prompt=$(python3 -c "print(' once'*128)")
for batch in 1 32; do
  switchyard bench "$model" "$prompt" --threads 4 --activations q8 --runs 5 --max-tokens 16 --batch-size "$batch"
done
switchyard bench "$model" "$prompt" --threads 4 --activations q8 --runs 5 --max-tokens 16 --prompt-cache 512
```

The [prefill timer](../../../src/Switchyard/Benchmarks/Benchmark.cs) covers KV restoration, any new positions and snapshot creation. First-token time also includes session creation, tokenization, the vocabulary projection and sampling. The full hit restores the final normalized activation and still computes fresh logits. With a 512-token limit, this model can retain up to 112 MiB of FP32 KV or 56 MiB of FP16 KV in addition to the active session. Replacement can temporarily need space for two snapshots.

[Regression tests](../../../tests/Switchyard.Tests/QwenTests.cs) compare all 151,936 logits for the same CPU and precision across serial, batched and cached evaluation. A separate Windows check compared eight output positions after each of four prompts with 0/27, 27/27, 27/38 and 5/6 cached tokens. All values matched with both KV precisions. Different precisions and different CPUs can produce different logits.

## HTTP comparison on the M1 Pro

Each cell measures median localhost request time through JSON parsing over five runs with one generated token, including template processing and scheduling. The services were warm. The synthetic prompt tests all produced matching trimmed text. See the [per-request CSV](prefill.csv). Times can vary with other activity on the host.

| Request | Prompt tokens | Reused by Switchyard / llama.cpp | Switchyard ms | llama.cpp ms |
| --- | ---: | ---: | ---: | ---: |
| Cache bypassed | 76 | 0 / 0 | 156.92 | 105.53 |
| Exact repeat | 76 | 76 / 75 | 4.73 | 9.95 |
| Changed ending | 77 | 67 / 67 | 34.99 | 22.44 |
| Cache bypassed | 268 | 0 / 0 | 593.53 | 367.63 |
| Exact repeat | 268 | 268 / 267 | 14.37 | 12.58 |
| Changed ending | 269 | 259 / 259 | 72.81 | 38.70 |

For a longer reply, a separate raw 64-token greedy decode on `Once upon a time` measured **107.79 tokens/s** for Switchyard and **106.57** for llama.cpp. The medians cover 63 decode steps. This short, repetitive prompt gives little evidence about sustained performance. See the [longer decode tests](sustained-decode.md).

### Answer checks

We also ran the [12 direct-answer tasks](../../../tests/qwen-tasks.json) once per engine and mode, with caching bypassed and a limit of 128. For greedy decoding, 9 of 12 trimmed answers matched. Both passed two strict checks. Switchyard generated 382 tokens in 4.35 seconds and llama.cpp generated 384 in 4.56 seconds. With sampling, 7 of 12 strings matched. Switchyard passed two strict checks and generated 352 tokens in 3.85 seconds. llama.cpp passed three and generated 322 in 3.52 seconds. Small differences in logits, token counts and host load can move these totals. They do not establish a general quality or speed ranking.

Switchyard's optional [MT19937 stream](../../../src/Switchyard/Runtime/Mt19937.cs) matches the draw order of the [reference CPU sampler](https://github.com/ggml-org/llama.cpp/blob/b13729/src/llama-sampler.cpp#L218-L248) with the tested libc++ build. [Tests](../../../tests/Switchyard.Tests/SamplerTests.cs) check fixed discrete draws and state refresh against C++. A shared random stream cannot guarantee identical candidates, probabilities or answers. The previous [output-limit comparison](qwen-peer.md) used Switchyard's default .NET stream.

### Reproduction

Use the same GGUF and [llama.cpp b13729 arm64 build](apple-silicon.md). Run the following commands in separate terminals and use the loopback ports each server prints.

```sh
model=models/Qwen3-0.6B-Q8_0.gguf
switchyard serve "$model" --model-id peer --port 0 --threads 4 --activations q8 --prompt-cache 512

model=models/Qwen3-0.6B-Q8_0.gguf
llama-server --offline --host 127.0.0.1 --port 0 --no-webui --cache-ram 0 -np 1 \
  -ngl 0 --device none -ctk f32 -ctv f32 -t 4 -tb 4 -c 4096 \
  --samplers 'top_k;temperature;min_p;top_p' --reasoning-format deepseek --jinja -m "$model" -a peer
```

1. Send sequential, nonstreaming `POST /v1/chat/completions` requests with a single user message, model `peer`, temperature 0, seed 42, top-k 20, top-p 0.8 and min-p 0. Set `enable_thinking` to false and `rng` to `mt19937` on Switchyard. Use `chat_template_kwargs.enable_thinking` set to false on llama.cpp. Warm each service with `Reply with OK.` and eight output tokens. Alternate the engine that runs first on successive measured pairs.
2. For each of 64 and 256 repetitions of ` once`, use one output token. With `cache_prompt` false, send one warm-up and five timed requests. Set it to true, prime the entry and time five exact repeats. Then append alternating suffixes ` blue` and ` green` to the original message for five more requests. Compare prompt lengths and cached counts from usage. The CSV labels these series `cold`, `warm` and `suffix` followed by the repetition count.
3. Run all tasks in file order at temperature 0 and then 0.7. Use the [same grading rules](../../guides/cli.md#answer-benchmarks) for both.
4. For raw decode, run `switchyard bench --threads 4 --activations q8 --max-tokens 64` and the [llama-completion command](apple-silicon.md) with four threads, 64 generated tokens, `--offline -ngl 0 --device none -ctk f32 -ctv f32`. Discard one warm-up for each. Switchyard times sampling in its decode loop. llama.cpp reports evaluation separately.

## Draft verification

As a control, we loaded the same 0.6B file twice on the M1 Pro. Use `switchyard bench "$model" --draft-model "$model" --draft-tokens 4 --activations q8 --threads 4 --max-tokens 32 --runs 3` and compare with `--batch-size 1`. All runs accepted 26 of 26 proposals over seven rounds and reproduced all 32 target IDs. Median verification time fell from 267.9 to 112.3 ms. The batched run still took 402.6 ms including the draft, versus 272.1 ms for its target alone. A useful draft needs to be cheaper. [Verification](../../research/inference-options.md#multi-token-prediction-and-external-drafts) remains a greedy benchmark experiment.
