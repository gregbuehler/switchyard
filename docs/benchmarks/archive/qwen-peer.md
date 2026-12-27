# Qwen3 output limits on Switchyard and llama.cpp

> **Historical measurements.** See the [benchmark index](../README.md) for current checks and the [CLI reference](../../guides/cli.md) for available options.

**December 27, 2026 · M1 Pro CPU · Qwen3-0.6B Q8_0.** A short output allowance explains most failures when the model can spend the whole response thinking. With direct answers, both engines finished all 12 requests at 128 tokens. Increasing that limit to 2,048 produced identical answers within each engine. The remaining errors included both wrong results and correct results in the wrong format.

## Results

Each row covers all 12 [tasks](../../../tests/qwen-tasks.json) once. Strict passes, format misses, wrong answers and truncations are mutually exclusive. A format miss means the result was right on review but the original output failed the strict check. Seconds per pass uses strict passes and charges the time of every failure. See the [per-request data](qwen-peer.csv).

| Mode | Limit | Engine | Strict passes | Format misses | Wrong | Truncated | Generated | Total s | s/pass |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Greedy direct | 2048 | Switchyard | 2 | 5 | 5 | 0 | 382 | 11.38 | 5.69 |
| Greedy direct | 2048 | llama.cpp | 2 | 5 | 5 | 0 | 384 | 6.30 | 3.15 |
| Direct | 128 | Switchyard | 2 | 4 | 6 | 0 | 374 | 9.87 | 4.94 |
| Direct | 128 | llama.cpp | 3 | 4 | 5 | 0 | 322 | 6.21 | 2.07 |
| Direct | 2048 | Switchyard | 2 | 4 | 6 | 0 | 374 | 8.97 | 4.48 |
| Direct | 2048 | llama.cpp | 3 | 4 | 5 | 0 | 322 | 4.51 | 1.50 |
| Thinking | 128 | Switchyard | 0 | 0 | 0 | 12 | 1536 | 18.29 | — |
| Thinking | 128 | llama.cpp | 1 | 0 | 0 | 11 | 1519 | 17.08 | 17.08 |
| Thinking | 2048 | Switchyard | 4 | 3 | 4 | 1 | 6220 | 77.86 | 19.46 |
| Thinking | 2048 | llama.cpp | 6 | 3 | 3 | 0 | 5550 | 77.41 | 12.90 |
| Low effort | 128 | Switchyard | 3 | 2 | 6 | 1 | 610 | 9.44 | 3.15 |
| Low effort | 128 | llama.cpp | 2 | 1 | 7 | 2 | 705 | 8.45 | 4.23 |
| Low effort | 512 | Switchyard | 3 | 3 | 6 | 0 | 1756 | 23.00 | 7.67 |
| Low effort | 512 | llama.cpp | 3 | 3 | 6 | 0 | 1703 | 20.83 | 6.94 |

## What changed

- **Greedy control.** Nine of twelve final strings matched across engines after trimming outside whitespace. The other three differed in wording or value, but all twelve grades agreed. Each engine got seven results right on review and passed two strict checks. Both computed `17 × 23 = 391` and added an explanation. Both returned the right three-digit regex inside Markdown. Both also chose the wrong semantic version.
- **Direct sampling.** At either limit, the difference in strict passes came from the queue task. llama.cpp answered `blue`. Switchyard answered `green`. No amount of extra output space changed these completed responses.
- **Unrestricted thinking.** At 128 tokens, 23 of 24 requests ended before a visible answer. Only llama.cpp's classification answer passed. At 2,048 tokens, Switchyard passed four and llama.cpp passed six. Both supplied three more correct numerical results with extra text. The extra strict passes for llama.cpp came from Python range summation and C# integer division. Switchyard spent all 2,048 tokens on the first regex problem without producing visible text.
- **Low effort.** Increasing the output limit from 128 to 512 raised the thinking ceiling from 32 to 128. All requests finished at 512. Each engine passed three strict checks and had three more correct results with formatting problems. Switchyard had the same number of strict passes at 128, while llama.cpp gained one. This comparison changes both thinking space and answer space.
- **Latency.** On the greedy control, generated token counts were nearly equal. The llama.cpp service completed the batch in 6.30 seconds versus 11.38 for Switchyard. On the longer unrestricted thinking workload, both took about 78 seconds and produced different token counts. These are complete request times. Use the [fixed-length decode measurements](apple-silicon.md) to compare kernel throughput.

The GGUF and inputs were matched. Different CPU implementations and random draws can still change generation. The sample is too small to rank the engines' answer quality in general. Run multiple seeds and held-out tasks before tuning the defaults.

## How to reproduce the comparison

The [12 tasks](../../../tests/qwen-tasks.json) use ten short answers and two regex tasks. We used the [pinned Qwen3-0.6B Q8_0 GGUF](../methodology.md#reference-artifacts) with SHA-256 `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031`, [Switchyard 360a764](https://github.com/gregbuehler/switchyard/tree/360a764) and the [official llama.cpp b13729 arm64 build](https://github.com/ggml-org/llama.cpp/releases/tag/b13729) from the [earlier decode comparison](apple-silicon.md). Both ran on an M1 Pro CPU with four threads and FP32 KV. The results include each engine's own prefill implementation.

```sh
model=models/Qwen3-0.6B-Q8_0.gguf
switchyard serve "$model" --port 0 --model-id peer --activations q8 --threads 4 --kv-cache f32

# In a second terminal
model=models/Qwen3-0.6B-Q8_0.gguf
llama-server --offline --host 127.0.0.1 --port 0 --no-webui --no-cache-prompt \
  --cache-ram 0 --parallel 1 -ngl 0 --device none -ctk f32 -ctv f32 -t 4 -tb 4 -c 4096 \
  --samplers 'top_k;temperature;min_p;top_p' --reasoning-format deepseek --jinja -m "$model" -a peer
```

- For each configuration, warm both servers with `Reply with OK.` and an eight-token limit. For each task in file order, send one nonstreaming `POST /v1/chat/completions` request to each server sequentially. Run Switchyard first on odd tasks and llama.cpp first on even ones. Set `model` to `peer`, supply the prompt in a single user message and use `max_tokens` for the output limit.
- Use seed 42, top-k 20, min-p 0 and no repetition penalty. Direct uses temperature 0.7 and top-p 0.8. The greedy control sets temperature to zero. Thinking uses 0.6 and 0.95. The explicit llama.cpp sampler order matches Switchyard. A shared seed does not synchronize random draws across implementations.
- Use `enable_thinking` in Switchyard and `chat_template_kwargs.enable_thinking` in llama.cpp. Set `cache_prompt: false` in llama.cpp. Check `/apply-template` against the [Switchyard rendering](../../../src/Switchyard/Models/Qwen/QwenTurn.cs) and verify the reported prompt lengths against the earlier [per-task counts](qwen-quality.csv). Both servers had enough context for every prompt and output allowance.
- For low effort send `reasoning_effort: "low"` to Switchyard. Set `chat_template_kwargs.enable_thinking` to true for llama.cpp. In [this version of llama.cpp](https://github.com/ggml-org/llama.cpp/blob/b13729/tools/server/server-common.cpp#L1623-L1635), use `reasoning_budget_tokens` and `reasoning_budget_message` to match the [Switchyard ceiling](../../guides/cli.md#effort). The opening tag costs one token. The message `"\nI should give the final answer now.\n"` and closing tag cost ten together. Supply 21 or 117 interior tokens to llama.cpp for ceilings of 32 or 128. On a separate calibration request for task 1, token log probabilities confirmed the closing marker at position 32 or 128. Models can close the block early.
- Time from sending the request through JSON parsing on localhost. Include all failed attempts when calculating seconds per strict pass. Exclude model load, warm-up, template verification and grading. Count completion tokens using each server's usage, including hidden reasoning. The CSV contains timings and grades without model text.
- Apply [the existing strict grader](../../../src/Switchyard/Benchmarks/AnswerBenchmark.cs) to final content only. Truncation always fails. Independently review finished misses for an unambiguous correct final value with extra text or markup. On the C# output task, a claimed output of `3.0` counts as wrong because the statement prints `3`. An explanation correctly identifying `3` counts as a format miss. For regex tasks, run a single fenced pattern against the original positive and negative examples. Keep this secondary judgment separate from the score a parser would get from the original response.
