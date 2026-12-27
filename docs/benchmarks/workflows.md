# Time per successful workflow

Use the existing task harness for conversations and client-side function calls. Each scored case begins with empty history. The session receives the actual previous answers and tool results on subsequent requests.

```sh
switchyard bench --tasks tests/qwen-workflows.json --effort none --temperature 0 \
  --activations q8 --max-tokens 64 --prompt-cache 512 --report workflows.json
```

The [example tasks](../../tests/qwen-workflows.json) contain two two-turn conversations and one function lookup. Use the same command with `--prompt-cache 0` and a new report filename for the uncached control.

## Writing tasks

- Use a top-level array of [answer cases](../guides/cli.md#answer-benchmarks). Each case can start with `system` and must contain a `prompt` and either `expected` or the regex checks. Optional `followUps` is an array of subsequent turns with the same grading fields. Only the first turn can set the system prompt.
- Each turn may have one `tool` fixture. Supply a function `name`, optional `description`, JSON Schema `parameters`, expected JSON object `arguments` and a string `result`. The engine only sees the definition. The benchmark checks a single model-generated call against its name and arguments, then inserts the fixed result under the call ID and requests the answer. An invalid, missing, repeated or incorrect call fails the task. The benchmark does not execute model-generated code or contact external tools.
- Every turn must pass. Stop on the first failed turn. The output limit applies per request, including requests that end in a function call. Direct-only templates skip the thinking baseline. A suite that offers functions requires a [supported template](../guides/http-api.md#function-calling).
- Every thinking mode has a separate prefix cache of the requested size. The warm-up does not populate it. Independent tasks within a mode can share prefixes. Reported prompt tokens include cached positions.

## Reading results

`msPerCorrect` divides elapsed time for **all** cases by the number that passed every turn. Time includes rendering, tokenization, prefill, generation, checking the call, supplying the fixture result and grading the answer. It excludes model loading, initial warm-up and external tool latency. `tokensPerCorrect` charges all generated tokens including reasoning, tool syntax and failed turns. Both ratios are null when nothing passes. Per-case counters include requests, completed turns, tool calls, cached prompt positions, generation and latency. Reports omit model text and tool inputs and outputs.

With Qwen3-0.6B Q8_0, M1 Pro CPU, four threads and the settings above, one run per configuration gave the following results.

| Cache tokens | Cases passed | Generated tokens | Total ms | ms per success |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 2/3 | 57 | 1,893 | 947 |
| 512 | 2/3 | 57 | 1,537 | 768 |

Both runs completed the two conversations and called the lookup with the correct arguments. The model used the returned color but added explanatory text and failed the exact answer check. These three cases test the harness. They are too few to establish comparative answer quality or a stable speedup.

## CPU prefill check

On the same M1 Pro, compare `34a1dca` with this revision using a raw prompt of 128 repetitions of ` once` including the leading space. Use `--threads 4 --runs 4 --max-tokens 4 --batch-size 32`, FP32 KV and no prompt reuse. Run the prior and current executables in that order, then reverse the order. Values below are the two series medians in prompt tokens per second.

| Activations | Prior | Current |
| --- | ---: | ---: |
| FP32 | 96.3, 95.5 | 153.8, 154.6 |
| Q8 | 438.5, 440.3 | 476.3, 456.3 |

The [previous CPU peer](archive/prefill.md#reproduction), llama.cpp b13729, measured a median 727 prompt tokens/s over five CPU runs with that prompt, four threads, FP32 KV, 512 context and one output token. Switchyard still has a fresh-prompt gap. Both new NEON paths share packed weight loads across four input positions. [CPU tests](../../tests/Switchyard.Tests/CpuTests.cs) cover partial groups and output tails.
