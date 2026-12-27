# Qwen3 answer quality and draft acceptance

> **Historical measurements.** See the [benchmark index](../README.md) for current checks and the [CLI reference](../../guides/cli.md) for available options.

**December 27, 2026.** Which model gets to a correct answer soonest? On a small set of short-answer tasks, a larger model solved more of the set and often needed fewer output tokens. Each token also cost more. A short thinking allowance helped the smallest model on one additional task. No single setting won on accuracy, time and token cost together.

The [head-to-head llama.cpp comparison](qwen-peer.md) repeats these tasks on the same 0.6B weights, separates format misses from wrong answers and tests output limits up to 2,048 tokens.

## How to read the results

- The [12 cases](../../../tests/qwen-tasks.json) include ten exact answers and two regex-writing tasks with positive and negative tests. Only the prompt reaches the model. Scoring uses the visible answer. Exact scoring rejects extra explanation even if the right number appears in it. Only finished answers can pass. Neither regex task passed in the four-model baseline.
- Use [per-attempt data](qwen-quality.csv) to distinguish a fast wrong answer from a request that never returned visible text. Divide **all** elapsed time or generated tokens by successful tasks, including the costs of failures. Report no ratio when nothing passes. First answer is the median time to first visible text among attempts with text. Some first samples are invisible.
- Times include rendering, tokenization, prompt processing, decoding and grading. They exclude model load, warm-up and terminal output. Counts include reasoning, visible output, formatting and EOS. Formatting and EOS explain any difference between the last two categories and total generation.
- Each setting ran once per task with seed 42 reset per attempt. Paired baselines alternate the first mode by task. All models use packed Q8_0 weights, four CPU workers, approximate Q8 activations and FP32 KV. The [sampling profiles](../../guides/cli.md#sampling) differ by mode. Kernel and processor differences can change the generated sequence. Treat these as diagnostics on two development machines. Repeat with more tasks and seeds before selecting defaults.

## Four sizes at 128 output tokens

Windows 11, Ryzen 7 5800X3D, AVX2. Direct answers use the template's empty thinking block. The same unrestricted thinking control that worked with a larger allowance below solved zero cases at this cap. Of 48 thinking attempts, 47 were truncated. Only one produced any visible answer text.

| Model | Direct correct | First answer | Generated | Tokens/correct | Seconds/correct | Correct/min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.6B | 2/12 | 0.54 s | 413 | 206.5 | 6.62 | 9.06 |
| 1.7B | 5/12 | 1.68 s | 463 | 92.6 | 8.28 | 7.24 |
| 4B | 6/12 | 4.34 s | 311 | 51.8 | 14.25 | 4.21 |
| 8B | 7/12 | 8.14 s | 229 | 32.7 | 19.85 | 3.02 |

The 8B model used about one sixth as many generated tokens per success as 0.6B. It still took three times as long per success. A throughput target alone would miss the five additional correct answers. A tokens-only target would miss the cost of processing the same prompt on a larger model.

**Memory and sustained decode.** Peak process working set and load after metadata parsing come from the paired task benchmark. Decode is a separate raw greedy control using `Once upon a time`, one warm-up and one measured run of 129 generated tokens. The first sample is excluded from both 64-step windows. Some early runs overlapped transfer of the larger model files. Load times and single-run speeds are indicative.

| Model | Load ms | Peak MiB | First 64 tok/s | Last 64 tok/s | Overall tok/s | p95 gap ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.6B | 345 | 1,322 | 62.48 | 60.78 | 61.61 | 17.5 |
| 1.7B | 618 | 2,520 | 20.90 | 20.92 | 20.91 | 50.1 |
| 4B | 1,362 | 5,006 | 9.07 | 9.02 | 9.05 | 114.3 |
| 8B | 2,623 | 9,207 | 4.91 | 4.82 | 4.86 | 211.3 |

## Does more effort help?

Apple M1 Pro, NEON. The [effort control](../../guides/cli.md#effort) limits thinking to a fraction of the **output** budget. This sweep used the 0.6B model with 128 total tokens. All 12 attempts reached the thinking ceiling at each positive level. Forcing an early close changes what the model generates next. Each cap produced visible text on all 12 cases.

| Effort | Thinking cap | Correct | Truncated | First answer | Tokens/correct | Seconds/correct | Correct/min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| none | 0 | 2/12 | 0 | 0.33 s | 187.0 | 3.64 | 16.47 |
| low | 32 | 3/12 | 1 | 0.55 s | 203.3 | 2.85 | 21.05 |
| medium | 64 | 3/12 | 1 | 0.85 s | 322.3 | 4.02 | 14.93 |
| high | 96 | 3/12 | 2 | 1.20 s | 448.0 | 5.37 | 11.18 |

Low and high solved the queue task in addition to extraction and classification. Medium added the request-rate calculation instead. A direct greedy control also solved 2/12. One extra pass can move the cost per success substantially on a set this small.

**Cross-check on Windows.** The same low-effort setting on the Ryzen machine solved just 1/12, with two truncations. All 12 attempts stayed within the 32-token thinking ceiling and produced visible text. That result and the difference between CPU kernels argue for keeping direct chat as the default until the sample is larger.

**Longer thinking control.** With 1,024 total tokens and no separate effort ceiling, thinking improved accuracy on both sizes. Each thinking run had one truncation. In a separate 128-token control, 0.6B spent all 1,536 generated tokens inside thinking blocks and solved nothing.

| Model | Mode | Correct | Thinking tokens | Answer tokens | Generated | First answer | Seconds/correct |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.6B | Direct | 2/12 | 0 | 362 | 374 | 0.30 s | 3.33 |
| 0.6B | Thinking | 4/12 | 4,772 | 402 | 5,196 | 3.16 s | 13.68 |
| 1.7B | Direct | 5/12 | 0 | 409 | 421 | 0.85 s | 4.03 |
| 1.7B | Thinking | 8/12 | 5,363 | 54 | 5,439 | 9.24 s | 17.85 |

## Greedy draft experiment

On the M1 Pro, Qwen3-0.6B proposed tokens for Qwen3-1.7B. These GGUFs contain ordinary decoder blocks with a single next-token projection, so this uses an [external draft and serial target verification](../../research/inference-options.md#multi-token-prediction-and-external-drafts). All 18 timed runs matched their 64-token greedy controls exactly. Each row has one paired warm-up and three timed pairs. Times are medians including both prefills for the paired path. Acceptance counts include wasted proposals in the denominator.

| Prompt | Width | Accepted | Committed/round | Target alone ms | With draft ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prose | 1 | 27/38 | 1.68 | 1,623 | 2,406 |
| Prose | 2 | 33/63 | 2.00 | 1,586 | 2,637 |
| Prose | 4 | 40/95 | 2.56 | 1,725 | 2,448 |
| Python | 1 | 31/34 | 1.88 | 1,541 | 2,056 |
| Python | 2 | 40/48 | 2.67 | 1,463 | 2,129 |
| Python | 4 | 49/64 | 4.00 | 1,500 | 2,194 |

The Python prompt at width four committed four tokens per round, including corrections or bonuses. Serial verification still paid for every target step. A block verifier would have to bring the full 16-round request below about 1.50 seconds to beat the median baseline. The draft path remains benchmark-only.

## Reproduce

Use the [CLI shortcut](../../guides/examples.md#run-locally) and place the selected files in `models`. Each link pins the exact GGUF revision. The desktop files were checked against these SHA-256 values.

| Model | SHA-256 |
| --- | --- |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/blob/23749fefcc72300e3a2ad315e1317431b06b590a/Qwen3-0.6B-Q8_0.gguf) | `9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031` |
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/blob/90862c4b9d2787eaed51d12237eafdfe7c5f6077/Qwen3-1.7B-Q8_0.gguf) | `061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a` |
| [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B-GGUF/blob/bc640142c66e1fdd12af0bd68f40445458f3869b/Qwen3-4B-Q8_0.gguf) | `8c2f07f26af9747e41988551106f149b03eb9b5cb6df636027b6bf6278473300` |
| [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B-GGUF/blob/7c41481f57cb95916b40956ab2f0b139b296d974/Qwen3-8B-Q8_0.gguf) | `408b955510e196121c1c375201744783b5c9a43c7956d73fc78df54c66e883d6` |

```sh
for size in 0.6 1.7 4 8; do
  model="Qwen3-${size}B-Q8_0"
  switchyard bench "$model" --tasks tests/qwen-tasks.json --threads 4 --activations q8 --seed 42 --max-tokens 128 --report "$size.json"
  switchyard bench "$model" --threads 4 --activations q8 --max-tokens 129 --profile --runs 1
done

for effort in none low medium high; do
  switchyard bench --tasks tests/qwen-tasks.json --threads 4 --activations q8 --seed 42 --max-tokens 128 --effort "$effort" --report "$effort.json"
done

for size in 0.6 1.7; do
  switchyard bench "Qwen3-${size}B-Q8_0" --tasks tests/qwen-tasks.json --threads 4 --activations q8 --seed 42 --max-tokens 1024
done

for prompt in 'Once upon a time' "$(printf 'def fibonacci(n):\n    ')"; do
  for width in 1 2 4; do
    switchyard bench Qwen3-1.7B-Q8_0 "$prompt" --draft-model Qwen3-0.6B-Q8_0 --draft-tokens "$width" --max-tokens 64 --activations q8 --threads 4 --runs 3
  done
done
```

Each report requires a new path. The CSV uses `direct` and `thinking` for paired runs, `greedy` for the additional direct run with `--temperature 0` and `none` for the separate effort sweep's direct run. Task numbers are one-based in the order of the JSON file. `capped` indicates that Switchyard forced the transition to the answer. A blank first-answer field means no visible text was emitted.
