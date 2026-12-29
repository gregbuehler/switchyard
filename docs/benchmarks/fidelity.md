# Testing changes to inference precision

A different greedy answer can start with two nearly tied logits changing order. Once the prefixes diverge, comparing all subsequent tokens confounds that first change with the effect of a different history. Measure three things separately.

| Question | Test | What to inspect |
| --- | --- | --- |
| Did the numerical behavior change? | Teacher forcing against an independent engine | Per-window loss, distributions and expert choices |
| Can the model still do the work? | Paired, graded requests | Regressions and gains by family, truncations, seconds per success |
| Did users get the answer sooner? | [Repository session](repository-session.md) | First visible text on new input, completed turn time, cache reuse and output length |

Keep byte equality for changes intended to preserve arithmetic. For a new precision mode, archive changed answers, check the objective requirements and inspect the numerical and task results before considering a default change. Set any acceptance limits before evaluating the held-out split. One matched session or a small score improvement cannot establish equivalence.

## Coder 30B results

We ran one pass per configuration on the [Windows test host](repository-session.md#host-and-builds). Both Switchyard modes used the same Release binary (SHA-256 `e678346a0e2752e17b6998749a2459934593c54814c449dd565ece605beb0ede`). The only flag changed was `--cuda-tensor-prefill`. Ordered refers to the usual prefill arithmetic. Both modes retained Q8 activations, FP16 KV and Flash-Decoding.

### Strict passes

| Cases | llama.cpp b13729 | Ordered | Tensor Core |
| --- | ---: | ---: | ---: |
| Expressions | 48/80 | 45/80 | 45/80 |
| Repair | 15/40 | 14/40 | 14/40 |
| Arithmetic | 16/60 | 15/60 | 15/60 |
| Tool call and result | 60/60 | 60/60 | 60/60 |
| JSON | 35/40 | 36/40 | 38/40 |
| Two-turn workflow | 54/60 | 49/60 | 52/60 |
| Retrieval | 15/60 | 10/60 | 9/60 |
| **Development** | [243/400](fidelity/peer-dev.jsonl) | [229/400](fidelity/ordered-dev.jsonl) | [233/400](fidelity/tensor-dev.jsonl) |
| **Held out** | [41/100](fidelity/peer-hold.jsonl) | [43/100](fidelity/ordered-hold.jsonl) | [44/100](fidelity/tensor-hold.jsonl) |

We started a fresh server for each column and ran development then held-out requests without restarting. First-turn prompt counts matched on all 500 inputs, up to 27,394 tokens. Some runs shared CPU resources with the offline reference generator. **Use these logs for scoring only.** See the [isolated replay](repository-session.md#tensor-core-prefill) for performance.

Against ordered attention the candidate gained six cases and lost two on development. The family bootstrap interval for the pass-rate change was −0.27 to +2.47 percentage points. On held-out tasks it gained three and lost two (−5.26 to +5.00 points). The example zero-loss gate fails. In particular, `repair-hold-006` and `repair-hold-008` regressed. Both requests used a short cached prefix and fewer than 128 new positions, so the new kernel could not have run directly on either request. Earlier requests can change subsequent placement. The services made 10,720 and 10,661 rolling expert replacements respectively. Treat this as a comparison of the complete running services.

To check those repairs, we started fresh processes with `--cuda-placement round-robin` and requested all ten held-out repairs in order with `cache_prompt` false. The [ordered](fidelity/ordered-control.jsonl) and [Tensor Core](fidelity/tensor-control.jsonl) processes returned identical answer hashes for all ten cases, with seven strict passes each. The new kernel ran on 181 positions across the requests. The regressions did not reproduce in this isolated check. Changing placement and caching together does not identify which part of the session caused them.

All three configurations exhausted 128 tokens on every held-out arithmetic case. All ten held-out JSON responses in each run failed strict parsing. Both limit what this workload tells us about the kernel. In separate 512-token retries the [peer](fidelity/peer-retry.jsonl) hit the limit twice and the [candidate](fidelity/tensor-retry.jsonl) three times. No retry returned the required integer alone with the correct value. The runner does not distinguish an incorrect calculation from an otherwise correct answer accompanied by extra text.

### Numerical agreement

In a [short CPU control](fidelity/short-cpu.json) with FP32 activations and KV, Switchyard matched 502 of 512 reference choices. The [Q8 and FP16 CUDA control](fidelity/short-cuda.json) matched 501. Neither measures the error from quantizing the GGUF. The long replay below uses the same source text with five scoring windows and fresh placement, without the HTTP session history.

| Start | Reference perplexity | Ordered perplexity | Tensor perplexity | Ordered KL | Tensor KL | Ordered top-1 | Tensor top-1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 7.2989 | 7.3361 | 7.3361 | .00360 | .00360 | 97.85% | 97.85% |
| 3,840 | 6.4812 | 6.4177 | 6.3992 | .00307 | .00299 | 98.05% | 98.05% |
| 7,936 | 2.2104 | 2.2114 | 2.2196 | .00241 | .00316 | 98.63% | 98.05% |
| 16,128 | 1.8805 | 1.8801 | 1.8800 | .00188 | .00246 | 98.63% | 99.22% |
| 32,512 | 2.3904 | 2.3863 | 2.3929 | .00216 | .00249 | 99.22% | 99.22% |
| **All 2,560** | **3.4231** | **3.4189** | **3.4213** | **.00262** | **.00294** | **98.48%** | **98.48%** |

Both [ordered](fidelity/ordered.json) and [Tensor Core](fidelity/tensor.json) paths matched the reference on 2,521 top choices, with different results by window. Top-five overlap fell from 95.39% to 95.24%. Expert overlap rose from 97.57% to 97.60%. The candidate increased perplexity by 0.07% over ordered and increased mean KL by 0.000316 nats. Its maximum KL was 0.178 at position 32,671. The same aggregate top-1 rate masks these changes. The reference is one quantized model on one code corpus.

### Streamed experts

We compared [attention-only prefill](fidelity/attention-8k.json) with [streamed MoE prefill](fidelity/moe-8k.json) on the same independent CPU reference from llama.cpp b13729. Both used the Qwen3-Coder 30B GGUF and [Windows settings](repository-session.md#streamed-moe-prefill). To reproduce, use the capture command below with just the first three starts, then run `replay` once with `--cuda-tensor-prefill` and once with `--cuda-moe-prefill 8192`. The second replay processed 6,912 unscored gap tokens through the large-batch path. All 1,536 scored positions ran one at a time. This comparison includes the change in expert residency. The opening window has no prefilled history.

| Metric | Attention only | Streamed experts |
| --- | ---: | ---: |
| Perplexity, reference 4.7111 | 4.7056 | 4.7287 |
| Mean KL from reference | 0.003250 | 0.003305 |
| Top choice agreement | 97.98% | 98.44% |
| Top five overlap | 95.81% | 95.91% |
| Selected expert overlap | 97.90% | 97.92% |

Perplexity rose 0.49% across the three windows and 1.29% in the window starting at 3,840. Top-choice agreement improved overall. These results cover positions through 8,447. The longer [repository replay](repository-session.md#streamed-moe-prefill) checks answers and timing without a logit reference at 32K.

#### Capability with streamed experts

The eight-request speed test used a fixed build. We started it with an empty prompt cache and ran all 400 development cases followed by all 100 held-out cases in the usual order. The measured cutoff was 128 positions. First-turn prompt counts matched the previous Tensor Core service on all 500 cases. The earlier service timings included competing work, so compare these files for grades only.

| Cases | Previous attention path | Streamed experts | Gains | Losses |
| --- | ---: | ---: | ---: | ---: |
| Development | [233/400](fidelity/tensor-dev.jsonl) | [233/400](fidelity/moe-dev.jsonl) | 10 | 10 |
| Held out | [44/100](fidelity/tensor-hold.jsonl) | [42/100](fidelity/moe-hold.jsonl) | 0 | 2 |

**The zero-loss check failed.** The family bootstrap intervals for the change in pass rate were −1.45 to +1.32 percentage points on development and −4.76 to 0 on held-out cases. The two losses were `repair-hold-001` (124 new positions) and `retrieval-hold-009` (16). Neither request met the cutoff. Earlier prompt processing can change cached KV, and the staging reservation changes which experts fit in device memory. There were 10,814 rolling replacements in the streamed run. Across both partitions all 75 tool cases passed. Keep this mode opt-in.

**Follow-up control.** Two fresh servers used `--cuda-placement round-robin` with 1,299 resident experts and zero replacements. We gave the [streamed server](fidelity/fixedMoe.jsonl) `--cuda-mib 7867 --cuda-moe-prefill 8192 --cuda-moe-min 128` so that its 81 MiB staging reservation left the same weights as the [attention-only server](fidelity/fixedTensor.jsonl) with `--cuda-mib 7786 --cuda-tensor-prefill`. This diagnostic uses a different cap from the timed benchmark. Both runs processed just `repair-hold-000`, `repair-hold-001`, `retrieval-hold-008` and `retrieval-hold-009` in that order with prompt caching. The first three answer hashes matched. Both passed the second repair. Only attention-only execution passed the last retrieval, which reused 13,695 positions in each run. Fixed placement alone did not remove that regression. The control leaves the effects of earlier KV arithmetic and cache handling unresolved.

```sh
dir=docs/benchmarks/fidelity
python3 tests/capability/compare.py "$dir/tensor-dev.jsonl" "$dir/moe-dev.jsonl"
python3 tests/capability/compare.py "$dir/tensor-hold.jsonl" "$dir/moe-hold.jsonl" --max-losses 0
```

### Projection precision

The [projection option](../guides/cuda.md#projection-precision) changes only the streamed matrix products. This comparison uses `--cuda-moe-prefill 8192 --cuda-moe-precision f16` with `--cuda-moe-min 256` or `--cuda-moe-min 512` and the [session command](repository-session.md#server-commands). A fixed cutoff makes dispatch reproducible. Inputs below it retain the previous attention-only arithmetic. The output buffer is available for temporary expert staging during prefill, restoring 1,299 permanent experts at the original 7,786 MiB cap. The old streamed configuration used Q8, 1,267 resident experts and a measured 128-position cutoff. Comparing these services includes all three changes.

The [CUDA fixture](../../tests/Switchyard.Tests/MoePrefillTests.cs) compares the final normalized hidden vector with a CPU run using expanded FP32 weights, before the vocabulary projection. FP16 reduced squared error on that fixture. On the real three-window replay the results were mixed. [FP16 streamed products](fidelity/prefill-fp16-trial.json) reduced perplexity from 4.7287 to 4.7220 and increased mean KL from 0.003305 to 0.003470. Top choice agreement fell from 98.44% to 98.05%. A [separate trial removing Q8 rounding from ordinary CUDA attention](fidelity/attention-fp32-trial.json) produced perplexity 4.7282 and mean KL 0.003297. We kept ordinary attention unchanged.

At a 256-token cutoff, the first 180 development requests matched the attention-only service. A 460-token tool request was the first eligible for streamed prefill. Tool-call hashes include randomly generated call IDs, so we compare graded names, arguments and follow-ups instead. Later structured responses differed. Different prompt histories can affect rolling placement and subsequent answers. We also tried 512 to keep short inputs on the original path. Both settings use the same executable (SHA-256 `d69c290e83d0129b494faf91107afbbb5b1eee7f5b1773d3f423d1c83ffe5f1b`). Each run started a fresh process for development, then continued with the 100 regression cases without restarting. The old held-out set informed this work, so it now serves as a regression suite.

| Service | Development | Regression | Regression gains / losses vs previous streamed |
| --- | ---: | ---: | ---: |
| Attention only | [233/400](fidelity/tensor-dev.jsonl) | [44/100](fidelity/tensor-hold.jsonl) | 2 / 0 |
| Previous streamed Q8 | [233/400](fidelity/moe-dev.jsonl) | [42/100](fidelity/moe-hold.jsonl) | Baseline |
| FP16, minimum 256 | [232/400](fidelity/fp16-dev.jsonl) | [41/100](fidelity/fp16-hold.jsonl) | 2 / 3 |
| FP16, minimum 512 | [233/400](fidelity/fp16-512-dev.jsonl) | [44/100](fidelity/fp16-512-hold.jsonl) | 3 / 1 |

**At 512, all categories matched the attention-only development totals.** One retrieval improved and one regressed. Against the previous streamed service, development had ten gains and ten losses. On the 100 regression cases, `repair-hold-001`, `repair-hold-006` and `retrieval-hold-006` improved, while `workflow-hold-012` regressed. The shift from 42 to 44 has a descriptive 95% family bootstrap interval of −2.00 to +7.37 percentage points. The zero-loss check still fails. Compared with attention-only execution, `retrieval-hold-009` also remains a miss. Tool calling stayed at 75/75. In the [speed test](repository-session.md#fp16-projection-replay), the four large reads qualify for both cutoffs. The four follow-ups fall below both.

```sh
dir=docs/benchmarks/fidelity
python3 tests/capability/compare.py "$dir/moe-dev.jsonl" "$dir/fp16-512-dev.jsonl"
python3 tests/capability/compare.py "$dir/moe-hold.jsonl" "$dir/fp16-512-hold.jsonl" --max-losses 0
```

#### Independent context checks

We added a new 64-case context split to check generalization. It tests retrieval from a different growing document, with one question per sixteenth and both forward and reverse lookups in every quarter. All 64 questions use the same inventory. Differences on this sample cannot establish a population-wide gain.

The columns below show strict passes for 16 questions at each depth. The headings give the prompt length on the first request in each group. Elapsed time sums all 64 requests, including generation, on one fresh process per row.

| Configuration | 4,442 | 8,852 | 17,672 | 35,312 | Passes | Elapsed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Previous Q8, 34,816 GPU slots](fidelity/previous-context.jsonl) | 11 | 10 | 7 | 7 | 35/64 | 354.12 s |
| [FP16, 34,816 GPU slots](fidelity/guard-context.jsonl) | 11 | 12 | 7 | 8 | 38/64 | 390.68 s |
| [FP16, 35,840 GPU slots](fidelity/fit-context.jsonl) | 11 | 12 | 7 | 7 | 37/64 | 68.86 s |

At the same 7,786 MiB cap, FP16 gained three answers and lost none. It also took 36.55 s longer. The first 35,312-position request exceeded the GPU window by 496 positions, pushing the tail onto the ordinary path. That request took 174.54 s with Q8 and 207.95 s with FP16.

**Capacity check.** We repeated the [FP16 settings](repository-session.md#fp16-projection-replay) with `--cuda-kv 35840 --cuda-mib 7882`. The extra 96 MiB kept 1,299 experts resident and let the streamed path process 496 more positions. The first 35,312-position request took 15.15 s. One answer changed and regressed (`inventory-context-1680-07`). This run tests a larger GPU budget. The 32K repository session fits the smaller window throughout.

To reproduce, start each configuration with an empty cache. Run the questions in order on the same process. The script defaults to port 19147 and model ID `bench`.

```sh
mkdir -p TestResults/context
python3 tests/capability/run.py --engine "$label" --split context --out "TestResults/context/$label-context.jsonl"
dir=docs/benchmarks/fidelity
python3 tests/capability/compare.py "$dir/previous-context.jsonl" "$dir/guard-context.jsonl"
python3 tests/capability/compare.py "$dir/guard-context.jsonl" "$dir/fit-context.jsonl"
```

## Replaying the same history

[The capture tool](../../tests/fidelity/reference.c) is a separate C program linked to [llama.cpp b13729](https://github.com/ggml-org/llama.cpp/releases/tag/b13729). The Switchyard runtime has no dependency on it. The example uses the [Coder 30B Q4_K_M file and repository snapshot](repository-session.md#host-and-builds). Run in the repository root with that Git history available. Use a CPU build in `$LLAMA` and an absolute path in `$model`.

```sh
mkdir -p TestResults/replay
dir=TestResults/replay
cc -std=c11 -I"$LLAMA/include" -I"$LLAMA/ggml/include" tests/fidelity/reference.c \
  -L"$LLAMA/build/bin" -Wl,-rpath,"$LLAMA/build/bin" -lllama -o "$dir/reference"
python3 tests/fidelity/corpus.py > "$dir/source.txt"
sha=$(python3 -c 'import hashlib,sys
with open(sys.argv[1],"rb") as f: print(hashlib.file_digest(f, "sha256").hexdigest())' "$model")
"$dir/reference" "$model" "$sha" "$dir/source.txt" "$dir/reference.bin" 8 512 0 3840 7936 16128 32512
```

The first number is the number of selected experts per layer (zero for a dense model), followed by rows per window and zero-based starts. Each row at position *i* predicts the observed token at *i + 1*. The corpus has 63,142 tokens with this tokenizer. These five windows score 2,560 positions in the first 33,024. The capture is about 1.5 GiB. Use new filenames for all outputs. Keep large captures in ignored storage.

The generator uses eight CPU workers, 128-position batches, FP32 KV, flash attention disabled and the same quantized GGUF. It saves the raw text, token IDs, every vocabulary logit and selected expert IDs by layer. Its route callback targets the pinned graph naming and expects every layer of a routed model to report the specified number of experts. Use a separate high-precision weights comparison to measure losses caused by quantizing the model itself.

Switchyard checks the GGUF hash, dimensions and every input token. It prefills gaps using the selected backend and scores each window one position at a time, always feeding the next **corpus** token. This checks how prefill affects subsequent predictions. It does not exercise free-running sampling, chat templates, prompt-cache restoration or rolling replacements driven by generated text. The first window has no preceding batched prefill and serves as a control.

```sh
replay() {
  switchyard bench "$model" --fidelity "$dir/reference.bin" --threads 8 \
    --activations q8 --kv-cache f16 --batch-size 128 --cuda-graphs --cuda-flash \
    --cuda-placement rolling --cuda-kv 34816 --cuda-mib 7786 "$@"
}
replay --report "$dir/ordered.json"
replay --cuda-tensor-prefill --report "$dir/tensor.json"
python3 tests/fidelity/compare.py "$dir/ordered.json" "$dir/tensor.json"
```

For a conservative check, omit CUDA settings and use `--activations f32 --kv-cache f32`. For a short control, generate a separate capture with only `8 512 0` after the output path. Compare runs using the same capture. A CPU reference made with different build flags can differ.

- Perplexity is the exponential of mean negative log probability of the observed next token. Delta NLL is Switchyard minus the reference, in nats per token. A negative value can coexist with numerical drift.
- KL is the full-vocabulary divergence from the reference distribution to Switchyard. Inspect the mean, 95th percentile and worst position. Top-1 is greedy agreement. Top-five overlap is intersection size divided by five. The disagreement margin is the largest reference lead over its own runner-up where the two top choices differ.
- Expert overlap counts shared IDs divided by selected slots, ignoring rank. First-expert agreement checks the leading choice. Both are averaged over all observed token-layer pairs.
- [The comparator](../../tests/fidelity/compare.py) reports candidate minus baseline for both comparisons to the same reference. This difference in KL is distinct from the KL between the two Switchyard distributions. Optional `--max-nll-increase`, `--max-kl-increase`, `--max-top1-drop` and `--max-expert-drop` apply to **each** window and the aggregate. Agreement limits are fractions. Violations return exit code 1.

## Scoring capability

The [frozen generator](../../tests/capability/cases.py) makes 500 parameterized cases. It includes 100 integer-expression tasks, 50 two-file repair fixtures, 75 arithmetic questions, 75 tool calls with scripted results, 50 JSON requests, 75 two-turn workflows and 75 retrieval requests against growing documents. The 400 development instances and 100 held-out instances use different template families. Multiple cases share the same underlying problem. Preserve the held-out cases for a frozen candidate. Once used for tuning, replace those families before making another held-out claim.

Start one compatible server at a time, using the [session commands](repository-session.md#server-commands) with alias `bench`, port 19147 and an empty cache. Keep the model, context, sampling and request order fixed. Run the same sequence on each engine. Check for competing work before comparing elapsed times.

```sh
# Set label to a distinct name for each server configuration.
for split in dev hold; do
  python3 tests/capability/run.py --engine "$label" --split "$split" \
    --out "$dir/$label-$split.jsonl"
done
python3 tests/capability/compare.py "$dir/ordered-dev.jsonl" "$dir/tensor-dev.jsonl"
python3 tests/capability/compare.py "$dir/ordered-hold.jsonl" "$dir/tensor-hold.jsonl" --max-losses 0
```

The example uses a zero-loss rule on previously passing held-out cases. It is a regression check for these cases. It provides no general statistical guarantee. The paired report lists gains and losses separately and resamples template families together for a descriptive 95% interval. A single family cannot estimate between-family variability. `--per-category N` and comparator `--sample` are for development smoke checks only.

To check budget sensitivity separately, start the same engine and run `python3 tests/capability/recheck.py "$dir/$label-hold.jsonl" --max-tokens 512 --out "$dir/$label-retry.jsonl"`. This retries every truncation in the original partition. Keep the original failures in the main score.

The [runner](../../tests/capability/run.py) sends greedy non-streaming Chat Completions requests with a 128-token limit per turn and cache reuse. Tool requests must name the right function, pass exact arguments and return the correct value after a simulated result. No external tools run. Code and single-line edits are checked by an allowlisted expression interpreter against undisclosed inputs. Model text is never executed. Format errors, truncation and incorrect follow-ups count as failures. Transport errors abort the run. Logs retain answer hashes and usage. Timing includes every attempted turn, including failures, divided by the number of successful cases. Use the separate streaming session to measure first text.
