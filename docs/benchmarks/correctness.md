# Measuring speed and correctness together

A task passes when all its required turns pass the original checks. Time per correct answer includes time spent on failures. Keep the task hash, seed, effort, sampling settings and token limit fixed when comparing implementations. Compare individual verdicts as well as the totals. All measurements below use local models. These small samples do not establish general accuracy.

## Device attention

This Windows test used a Ryzen 7 5800X3D, RTX 3080, eight threads, Q8 activations and FP32 KV. The [pinned Coder Q4_K_M](methodology.md#reference-artifacts) ran with seeded rolling placement and a combined 6,144 MiB cap. We used the [37-token C# prompt and separate calibration trace](archive/sustained-moe.md#reproduce), 257 greedy generated tokens, profiling, no prompt reuse, a warm-up and two measured runs per process. The cap and hardware are examples.

| Build and attention location | Decode tok/s | First token ms | p95 gap ms | Projection syncs/step | Resident experts |
| --- | ---: | ---: | ---: | ---: | ---: |
| `656012c` host | 44.33 | 385.8 | 28.8 | 97 | 1,940 |
| Updated host | 46.22 | 388.3 | 27.9 | 97 | 1,940 |
| Updated CUDA, 512 positions | 48.53 | 363.7 | 25.7 | 49 | 1,902 |

The three completions matched after trimming outer whitespace. In each build the measured token IDs matched its warm-up. Reserving 96 MiB for [device attention](../guides/cuda.md#device-attention) displaced 38 experts. The CPU path now schedules only selected experts, specializes single-position AVX2 Q4_K projection and shares K-quant unpacking for two-position batch tails. In two CPU-only processes per build with 129 generated tokens, decode went from 15.24–15.28 to 15.47–15.50 tok/s. The short prefill timings overlapped.

A separate dense Qwen3-0.6B Q8_0 test used the same C# prompt, 193 generated tokens and a 1,024 MiB CUDA cap. A 256-position mirror reduced projection syncs from 57 to 29 per step. Median decode rose from 162.44 to 207.75 tok/s. Both completions matched. These are short runs on one GPU. The host path remains the default.

### Reproduce the task check

Create `train.json` with the [calibration command](archive/sustained-moe.md#reproduce). Run from the repository root in Bash or Zsh. Report paths must be new.

```sh
model=models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf
args=(--threads 8 --activations q8 --cuda-mib 6144 --cuda-placement rolling
      --cuda-routes train.json --temperature 0 --effort none --max-tokens 64)
switchyard bench "$model" "${args[@]}" --tasks tests/qwen-quality.json --report host.json
switchyard bench "$model" "${args[@]}" --cuda-kv 512 --tasks tests/qwen-quality.json --report device.json
switchyard compare host.json device.json
```

Both runs passed the same **17 of 24** [original tasks](../../tests/qwen-quality.json). Both used 284 generated tokens. Host attention took 973.0 ms per strict success and device attention took 937.7 ms. Each suite ran once, excluding loading and warm-up.

- Tasks 6, 8, 21 and 22 failed the requested format. The diagnostic checks an entire integer equality, comma-separated fields with whitespace removed around each field, or the contents of a single Markdown fence. The result must still pass the original comparison or executable tests. No substring matching or partial credit is used.
- Tasks 2 and 13 hit the 64-token limit. Task 19 failed its integer-expression check. A timeout or an unfinished conversation cannot earn format credit.
- `formatMisses` counts verified format failures on the final turn. `verifiedAnswers` adds them to strict passes, yielding 21 here. The speed and token metrics use only the 17 strict successes. Reports omit answer text and reasoning.

`compare` checks matching task hashes, limits, modes, effort, sampling settings, seeds and attempt counts. It prints changed task numbers and exits 3 if any previously correct task fails, even when the total improves. Exit 0 means no lost passes, which can also happen if neither run passed anything. Incompatible reports exit 1. Inspect model, hardware, cache and execution settings separately. Choose one variable to change per pair.

## Constrained answers

`run --format integer` permits an optional minus sign and one or more digits. `run --format time` permits a valid 24-hour HH:MM value. Both use local direct Qwen chat. A token mask is applied before sampling. An end token must still fit the output budget. Neither option supplies the value, fixes arithmetic or guarantees completion.

```sh
switchyard run "$model" "What is 17 times 23?" --temperature 0 --format integer
tasks=(--cuda-kv 512 --prompt-cache auto --cache-continuations --tasks tests/qwen-formats.json)
switchyard bench "$model" "${args[@]}" "${tasks[@]}" --report free.json
switchyard bench "$model" "${args[@]}" "${tasks[@]}" --constrain --report masked.json
switchyard compare free.json masked.json
```

The [additional 24 tasks](../../tests/qwen-formats.json) include arithmetic, code reading, clocks and four two-turn conversations. Each turn declares its own `format` independently of its expected answer. `--constrain` applies only to annotated turns, requires direct answers and excludes tool turns. The original quality file is unchanged.

| Coder Q4_K_M | Strict | Truncated | Generated | Tokens on failures | ms/correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Free | 12/24 | 1 | 310 | 244 | 1,223.2 |
| Constrained | 13/24 | 0 | 113 | 41 | 947.3 |

Task 22 gained a pass. Task 7 finished with a wrong value instead of truncating. No task lost a pass. On the four conversation tasks alone, the CPU-only constrained control reused 132 prompt positions. [Caching completed answers](../guides/prompt-cache.md#completed-answers) increased that to 144. Each passed three conversations and generated 31 tokens. The CPU and hybrid runs differed on one conversation, so check backend changes independently.

On Apple silicon, Qwen3-0.6B Q8_0 with four CPU threads and Q8 activations scored 0/24 under both policies on this additional suite. The mask reduced generated tokens from 1,096 to 713 but produced ten repeated tails. Keep this fixture for execution checks. Evaluate a reasoning-capable MoE separately before recommending a format or effort policy.

## Independent numerical check

For longer histories, [replay a fixed corpus](fidelity.md) and compare numerical behavior by depth alongside a paired capability evaluation.

The [reference generator](../../tests/peer/coder.c) uses [llama.cpp b13729](https://github.com/ggml-org/llama.cpp/releases/tag/b13729) on CPU with FP32 KV and flash attention disabled. Only the test assembly embeds its [capture](../../tests/peer/coder.json). Switchyard has no llama.cpp runtime or build dependency. We used the Windows x64 CPU archive with SHA-256 `3b6294cce190079e62d8d331557991d0ce88108451f1d34b4b187679eb6e1f4a`.

The [numerical test](../../tests/Switchyard.Tests/CoderTests.cs) checks all 27 rendered prompt IDs, then eight next-token decisions for task 6. At each position it compares the scores of the peer's top eight tokens and the eight selected experts at every layer. After a disagreement it feeds the peer prefix back to Switchyard. Expert overlap ignores rank. First-expert agreement measures rank one separately. The CUDA check uses a smaller 1,408 MiB cap and 64 KV positions.

| Switchyard path | Greedy match | Expert overlap | First expert | Logit RMS error | Max error |
| --- | ---: | ---: | ---: | ---: | ---: |
| CPU Q8 activations | 8/8 | 3,024/3,072 | 379/384 | 0.43193 | 0.96570 |
| CUDA attention and partial experts | 8/8 | 3,045/3,072 | 377/384 | 0.34433 | 0.87804 |

Both paths agree on this short prefix. The differences in routing and logits remain measurable. These checks complement the independent FP32 layer test and the strict answer suite.

```sh
export SWITCHYARD_CODER_GGUF="$model"
dotnet test -c Release --filter FullyQualifiedName~CoderTests
# On a CUDA host
SWITCHYARD_TEST_CUDA=1 dotnet test -c Release --filter FullyQualifiedName~CoderTests
```

To inspect a fresh capture, point `LLAMA` at a checkout of the pinned tag built with CPU libraries in `build/bin`. Use a separate output file. CPU architecture and build flags can affect the numbers.

```sh
cc -std=c11 -I"$LLAMA/include" -I"$LLAMA/ggml/include" tests/peer/coder.c \
  -L"$LLAMA/build/bin" -Wl,-rpath,"$LLAMA/build/bin" -lllama -o /tmp/switchyard-peer
/tmp/switchyard-peer "$model" > /tmp/switchyard-peer.json
```
