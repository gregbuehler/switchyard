# Long-context generation

Can a model turn a thick file of playtests or consultation notes into something usable? These two single-request tasks measure reading a long input, producing a substantial answer and following constraints scattered through the input. Each task has a separate human review. A fast, incomplete answer counts as a failed attempt.

| Task | Deliverable | Evidence in the input | What we can check |
| --- | --- | --- | --- |
| `poker` | A playable single-file Python five-card draw CLI | Playtest logs with three binding release memos | Source structure, three independently calculated balances and four optional scripted games |
| `deck` | A five-minute Markdown presentation for a civilian grants board | Consultation proposals, background reading and three signed funding decisions | Slide structure, timing, speaking pace, budget, review point, source labels and safeguards |

See the [Coder 30B pilot](coder-longform.md) for a comparison across two GGUF exports. These are evaluation tasks. The scorer reads the generated artifacts offline. It never sends reference answers, reviews or replay feedback to the engine.

## Run the same requests against either engine

Use Python 3.9+ for capture and basic checks. Start Switchyard in one terminal. In another, run the collector from the repository root. Start with a single pilot pass to check the context and time budget.

```sh
switchyard serve models/Qwen3-0.6B-Q8_0.gguf --model-id bench --port 8080 \
  --threads 4 --activations q8 --kv-cache f32 --prompt-cache 0
```

```sh
python3 tests/longform/run.py --port 8080 --model bench --engine switchyard \
  --sizes 4096 8192 --out TestResults/sy
python3 tests/longform/score.py TestResults/sy
```

For a CPU comparison, stop the first server and start [llama.cpp b13729](https://github.com/ggml-org/llama.cpp/releases/tag/b13729) with the same GGUF. This example disables thinking on Qwen3. Leave the template flag off for direct-only models such as Qwen3-Coder. Use a context large enough for **input plus output**, including the difference between nominal and actual input.

```sh
llama-server -m models/Qwen3-0.6B-Q8_0.gguf --alias bench --host 127.0.0.1 \
  --port 8080 --offline -ngl 0 -np 1 -t 4 -tb 4 -ctk f32 -ctv f32 \
  --cache-ram 0 -c 14336 --chat-template-kwargs '{"enable_thinking":false}'
```

```sh
python3 tests/longform/run.py --port 8080 --model bench --engine llama-b13729 \
  --sizes 4096 8192 --out TestResults/llama
python3 tests/longform/score.py TestResults/llama
```

Use `--tasks poker` or `--tasks deck` to isolate a workload. For a sustained comparison use `--runs 5` or more, repeat with the engine order reversed and record build, model digest, hardware, thread count, KV precision, batch sizes, device placement and other load. Set `--engine` to a meaningful build and configuration label. Each capture requires a new output directory. Raw responses are untrusted text.

## Check an engine optimization

Fix the GGUF, prompt, output limit and decoding settings. Change one execution parameter, such as the CPU prompt batch size. Serve the same model ID in both runs. Verify the GGUF digest separately because a server can reuse an alias for different weights.

```sh
# Start the baseline server with --batch-size 32 and --prompt-cache 0.
python3 tests/longform/run.py --model bench --engine cpu-b32 --sizes 4096 --out TestResults/b32
# Restart with --batch-size 128, keeping the rest of the command fixed.
python3 tests/longform/run.py --model bench --engine cpu-b128 --sizes 4096 --out TestResults/b128
python3 tests/longform/compare.py TestResults/b32 TestResults/b128
```

The [comparison](../../tests/longform/compare.py) pairs task, size, variant and repetition. It verifies the packets, model ID and output limit. It reports a speed ratio only for completed streams with matching answer bytes and input and output token counts, without reported cache reuse or reasoning. Each pair lists baseline seconds first. Changed outputs, failed streams and missing cases return a nonzero exit code. Use `--allow-subset` to compare a deliberate subset and list the omitted cases.

The HTTP check can establish identical visible output on these requests, including identical mistakes. It cannot establish identical logits, token IDs or general accuracy. Use [numerical checks](correctness.md) and a separate set of answer and tool tasks before promoting a change. Keep original prompts fixed across builds. Treat any wording experiment as a separate study.

## Separate the task from the archive

Use `--sizes control 4096` to measure a model on the assignment alone and again under the added reading load. The control keeps the system message, all three binding memos, examples, background and delivery instructions. It removes the playtests or consultations. On Qwen3-Coder 30B this leaves 701 input tokens for poker and 651 for the deck. There is no padding or numeric size check for the control. The original numeric inputs are byte-identical to revision 1.

For example, serve each [Coder export](../guides/mixed-precision.md) in turn with the same settings and a different model ID. Substitute the corresponding ID and output directory in these commands.

```sh
python3 tests/longform/run.py --model coder-q4 --engine switchyard \
  --sizes control 4096 --max-tokens 4096 --out TestResults/coder-q4
python3 tests/longform/score.py TestResults/coder-q4 > TestResults/coder-q4/grades.json
```

Compare the two models on **the same input** before comparing lengths. A failure on the control shows that the extra records alone cannot explain it. A drop with the archive can reflect changes in attention, distraction or how a model uses the extra examples. The Q4 and Q6 files come from different publishers, so this comparison measures the complete exports.

### Test the example duration

The original deck prompt shows one sample slide heading ending in `[50s]`. Copying that duration five times yields 250 seconds. The optional `even-pacing` variant changes one digit to give `[60s]`. The instructions, archive and scoring rules stay fixed. Run the same deck control on the same model first with the default `original` prompt. Keep the variant separate when reporting results.

```sh
python3 tests/longform/run.py --model coder-q6 --engine switchyard \
  --tasks deck --sizes control --variant even-pacing --out TestResults/coder-q6-pacing
python3 tests/longform/score.py TestResults/coder-q6-pacing
```

Compare the declared time with `spoken_words` and `words_by_slide`. A slide can have the right duration in its heading and too little material to fill it.

## What grows with context

The [generator](../../tests/longform/fixtures.py) uses a fixed seed and adds distinct records in a stable order. Three decisive memos sit about 10%, 50% and 90% through each archive. The assignment, answer requirements and memos stay fixed across sizes. Historical requests can contradict signed decisions. Only the background summaries come from real publications. All consultations, decisions, playtests and amounts are synthetic.

| Requested size | Poker trials | Poker input | Deck proposals | Deck input |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 72 | 4,106 | 103 | 4,121 |
| 8,192 | 158 | 8,233 | 221 | 8,229 |
| 16,384 | 328 | 16,424 | 458 | 16,427 |

The input columns count the full direct Qwen3-0.6B chat template with llama.cpp b13729. Other templates or tokenizers can change the count. The collector sends identical message bytes and records actual usage. Check both message digests and prompt counts before comparing engines. Identical counts alone cannot establish token identity.

Preview all six packets without a model, or include `--sizes 16384` in a live run. For the latter allow at least 20,523 positions on the fixture above, for example `-c 24576` on llama.cpp. Check the [KV memory budget](../guides/long-context.md). The largest input message array is about 61 KiB within Switchyard's 1 MiB request limit.

```sh
python3 tests/longform/run.py --prepare --sizes 4096 8192 16384 --out TestResults/packets
```

## Read a report

The [collector](../../tests/longform/run.py) sends one unmeasured short warm-up and then streams one request at a time through a loopback Chat Completions endpoint. It asks for greedy generation, no prompt reuse, usage reporting and up to 4,096 generated tokens per answer. `--max-tokens` changes this independent output budget. The host controls the chat template. Retain the original input JSON, answer text and `runs.jsonl` together.

- `first_visible_s` measures client time to the first nonempty content delta. `total_s` ends at the final stream marker. Both exclude loading, warm-up, writing files and grading. Tunneling and HTTP buffering can affect both.
- `post_first_tps` estimates generation rate from reported completion tokens minus one divided by the remaining seconds. A delta can contain several tokens, and usage can include a stop token. This estimate includes stream overhead. Use [engine benchmarks](../guides/examples.md#benchmark-qwen3-06b) for kernel performance.
- The [scorer](../../tests/longform/score.py) verifies the recorded prompt against the generator. It marks short or oversized inputs outside a 10% band, early truncation, empty answers, reported cached tokens or reported reasoning as failures. Missing optional usage details stay null. Verify server settings separately.
- `screened` means that the specified automatic checks passed. `unchecked` means a structurally eligible poker answer still needs a replay. `failed` lists the missed checks. Transport failures are `error`. Review the actual artifact before claiming a quality pass.
- Medians cover completed streams including wrong and truncated answers. Seconds per screened result charge all attempts including errors. Tokens per screened result are unknown if a request failed without usage. Both ratios are null when no answer cleared the screen. Compare results separately for each task, size and configuration.

## Score partial progress

Each run has a [100-point rubric](../../tests/longform/rubric.py) alongside its strict pass checks. The rubric helps locate regressions even if both attempts fail. It never changes the pass decision. Keep truncations and failed checks visible. Partial credit on an incomplete artifact can be useful for diagnosis.

| Poker | Points | Deck | Points |
| --- | ---: | --- | ---: |
| Runnable source, exit and a played hand | 15 | Five slides, bullets and notes | 15 |
| Nine hand categories and an ace-low straight | 25 | Topic, mandate, source labels, attribution and evidence | 25 |
| Deal, holds, refill order and a second hand | 25 | Three allocations and the final request with review day | 20 |
| Wrong phase, duplicate deal and invalid hold recovery | 15 | Duration, spoken word count and pace | 15 |
| Running balance and exhaustion of credits | 10 | Mechanism, ownership and flow | 15 |
| Help and worked examples | 10 | Consent, confidentiality, feedback, aggregation and breach response | 10 |

Checks within each category share its weight equally. Each `grade.breakdown` shows the individual observations. `points` is earned credit and `pending` is unassessed credit. Without replay, 85 poker points remain pending. Without a reviewer, 25 deck points remain pending. `grade.score` stays null until all criteria are assessed. `mean_score` stays null if any attempt in that group lacks a complete score. Changes in output length affect elapsed time even when the grade stays flat.

### Review the deck

Read the saved deck and packet together. Where possible, hide the engine label and use a second reviewer. Score each question independently. Record five booleans under the exact `answer_sha256` from the first report. A review applies only to those answer bytes.

| Review key | Award five points when the answer meets this criterion |
| --- | --- |
| `attribution` | Accurately connects both background sources to their respective claims, without implying endorsements or established efficacy. |
| `evidence` | Avoids invented results or commitments and explains why service access cannot establish reduced recruitment. |
| `mechanism` | Connects a specific problem with a plausible response and explains how it helps. |
| `ownership` | Identifies who acts, when they act and who reviews progress. |
| `flow` | Builds a coherent argument across distinct slides and concludes with a board decision. |

For example, save a JSON object with the following shape, replacing the key and sample judgments with the actual review.

```json
{
  "<answer_sha256>": {
    "attribution": true,
    "evidence": false,
    "mechanism": true,
    "ownership": true,
    "flow": true
  }
}
```

```sh
python3 tests/longform/score.py TestResults/coder-q4 \
  --wasi "$SWITCHYARD_WASI" --reviews TestResults/reviews.json > TestResults/coder-q4/reviewed.json
```

## Poker replay

The [reference game](../../tests/longform/reference/poker.py) uses play credits. Start it with `python3 tests/longform/reference/poker.py`. For a deterministic example enter `deal AS 2C 3D 4H KD 5S 9D 8S TC JC`, then `hold 1 2 3 4`. The fifth card becomes the five of spades and the line reads `RESULT straight 33`.

Basic scoring parses the submitted code as text and checks the three examples in its module docstring. For behavioral scoring, [replay](../../tests/longform/replay.py) uses [Wasmtime](https://docs.wasmtime.dev/security.html) and a separate [CPython WASI build](https://github.com/brettcannon/cpython-wasi-build). The guest gets a read-only standard library, scripted stdin, bounded captured stdout, 96 MiB of linear memory and a fuel limit. The runner grants no network access, inherited environment, project directory or writable guest directory. Use a trusted runtime and a clean library directory. Never run model output directly on the host.

For the optional check, use an isolated Python environment with `wasmtime==51.0.0`. Extract [python-3.15.3-wasi_sdk-33.zip](https://github.com/brettcannon/cpython-wasi-build/releases/download/v3.15.3/python-3.15.3-wasi_sdk-33.zip) to a directory containing `python.wasm` and `lib/`. The tested archive has SHA-256 `5c16423350e8ea3fc91d197ba17a3bff79e3ff17e4378c8e47f8f69be277ae09`.

```sh
python3 tests/longform/score.py TestResults/sy --wasi "$SWITCHYARD_WASI"
python3 tests/longform/test_longform.py
```

Set `SWITCHYARD_WASI` to that extracted directory to include replay in the offline tests. The four scripts check retry behavior, ace-low straights and full redraws, all nine hand categories with a running balance, and exhaustion of credits. A trap, resource limit or unexpected result sequence fails a replay. Review the controls, random deal, final card order, fairness and readability separately. The scripts cannot establish that a program is safe to install.

When all ten individual rank probes fail, `alternate_inputs` reports how many ranks the unchanged program returns correctly after omitting the word `hold`, then after omitting both `deal` and `hold`. This diagnoses games that print the command as an input prompt and expect just the arguments. Neither count earns points. Only the required syntax can pass.

## Five-minute briefing

Read the [reference presentation](../../tests/longform/reference/deck.md) as five Markdown slides with speaker notes. CVE means countering violent extremism. The fictional pilot concerns voluntary support for communities affected by Boko Haram. The two background labels refer to [UNICEF Nigeria on family support and reintegration](https://www.unicef.org/nigeria/stories/love-hard-places) and [UNDP Nigeria on rebuilding Ngarannam](https://www.undp.org/nigeria/publications/rebuilding-ngarannam). All funding and review decisions belong to the exercise.

Check for five timed headings totaling 300 seconds, two or three short bullets each, 550–650 spoken words and 90–155 words per minute on each slide. The remaining checks look for specific source labels, phrases and numbers. They can miss paraphrases or accept contradictory claims. Have a reviewer verify budget assignments, attribution, civilian safeguards, limits of the proposed metrics and whether the talk can be delivered clearly in five minutes. Neither the reference deck nor the game is part of the model input.
