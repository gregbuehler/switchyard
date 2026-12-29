# Unsloth compatibility, NVFP4 and Strata

Research snapshot · 27 December 2026 · [Engine survey](moe-survey.md) · [CUDA measurements](../benchmarks/cuda-attention.md)

**20 of 26 standalone Coder exports pass planning**, up from 12 in the original audit. All 20 now report chat and tool support. A complete model run is still needed to measure answer quality and throughput for a particular export.

## Which Unsloth files work?

Switchyard checks the [architecture, tokenizer and tensor encodings](../../src/Switchyard/Models/ModelConfig.cs) inside each GGUF. The publisher and filename alone cannot establish compatibility.

Both audits ran `inspect` and `plan` on the same [Unsloth Qwen3-Coder 30B A3B Instruct release](https://huggingface.co/unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF/tree/b17cb02dd882d5b6ab62fc777ad2995f19668350). The [current results](unsloth-coder.csv) list tensor types, missing encodings and memory estimates. The split BF16 release was outside the audit.

| Coder variants | Result |
| --- | --- |
| Q3_K_M, Q3_K_S, Q4_K_M, Q4_K_S, Q5_K_M, Q5_K_S, Q6_K, Q8_0 | Passed both audits |
| UD-Q3_K_XL, UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL | Passed both audits |
| Q2_K, Q2_K_L, UD-Q2_K_XL | Now pass with Q2_K |
| Q4_0, Q4_1, IQ4_NL, IQ4_XS | Now pass with the four new four-bit encodings |
| UD-Q8_K_XL | Now passes with F16 weights |
| UD-IQ1_M, UD-IQ1_S, UD-IQ2_M, UD-IQ2_XXS, UD-IQ3_XXS, UD-TQ1_0 | Still rejected. All six need IQ3_XXS and IQ3_S. Five also need other encodings. |

**Tool calling is a separate check.** The original twelve reported `tools False`. The [Coder adapter](../../src/Switchyard/Models/Qwen/CoderTools.cs) now recognizes the Unsloth template shared by all 26 files, and all 20 accepted files report `tools True`. We confirmed identical template hashes across the release. The [pinned UD-Q4_K_XL test](../../tests/Switchyard.Tests/UnslothCoderToolTests.cs) matched four independent Jinja renders covering nested parameters, earlier calls, tool results, custom system text and ordinary chat. Running the [HTTP tool loop](../guides/coder-tools.md) with the complete weights tests whether the model actually selects and calls a tool correctly.

### Cost at a fixed GPU budget

| Coder file | Total packed weights, MiB | Routed weights selected per token, MiB | GPU experts with FP32 KV | GPU experts with FP16 KV |
| --- | ---: | ---: | ---: | ---: |
| Q4_K_M | 17,691 | 1,046 | 1,938 | 2,149 |
| UD-Q4_K_XL | 16,841 | 992 | 2,035 | 2,258 |
| Q4_K_S | 16,642 | 981 | 2,068 | 2,294 |
| Q4_0 | 16,569 | 977 | 2,078 | 2,305 |
| Q4_1 | 18,298 | 1,080 | 1,860 | 2,065 |
| IQ4_NL | 16,503 | 972 | 2,086 | 2,313 |
| IQ4_XS | 15,614 | 918 | 2,219 | 2,460 |

This model contains 6,144 experts across 48 layers. The audit generated both CUDA previews for every accepted export using round-robin placement and a 7,168 MiB budget shared between weights and 6,144 positions of device KV. The original twelve retained the same estimates. With FP32 KV, UD-Q4_K_XL fits 97 more experts than Q4_K_M and IQ4_XS fits 281 more. These counts are projections before checking free device memory. Actual route hits, bandwidth, answer quality and time per successful answer need a live comparison. Q4_K_S is a useful control because its size is close to the UD export.

The audit used the first 8 MiB of each Coder file, including the complete tensor directory, with the published byte length preserved in a sparse local file for range validation. These checks validate metadata, selected tensor shapes, offsets and plans. They cannot validate the weight payload. To reproduce on complete files, use the following commands with each candidate.

```sh
model=models/Qwen3-Coder-30B-A3B-Instruct-UD-Q4_K_XL.gguf
switchyard inspect "$model"
switchyard plan "$model"
for kv in f32 f16
do
  switchyard plan "$model" --activations q8 --batch-size 128 \
    --cuda-mib 7168 --cuda-kv 6144 --kv-cache "$kv"
done
```

### The same suffix can mean different things

On [Qwen3-0.6B](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/tree/50968a4468ef4233ed78cd7c3de230dd1d61a56b), UD-Q4_K_XL includes 20 IQ4_XS tensors, including `blk.3.attn_k.weight`. Coder UD-Q4_K_XL contains only F32, Q4_K, Q5_K and Q6_K. The small model’s UD-Q4_K_XL, UD-Q5_K_XL, UD-Q6_K_XL and UD-Q8_K_XL variants passed planning with tools and thinking enabled. Its UD-Q2_K_XL and UD-Q3_K_XL still require unsupported IQ types.

Two small-model checks used complete weights on Apple Silicon. The [UD-Q4_K_XL run](../architecture/k-quants.md#verification) matched every logit over 16 greedy steps between packed and expanded FP32 runs. Greedy chat identified Paris with FP32 and Q8 activations. An earlier UD-Q6_K_XL check also produced `Paris.` (SHA-256 `0d7df206be8dfac0267b24b97b6f062b31a8655ef770a74e82a38c262efb570ba`). For prior full Coder inference see the [Q3_K_S comparison](../benchmarks/expert-precision.md).

### Qwen3.6 hybrid and MTP

The new [CPU text decoder](../architecture/qwen35.md) handles `qwen35moe`, which mixes [Gated DeltaNet and gated attention](https://huggingface.co/Qwen/Qwen3.6-35B-A3B). Using 16 MiB prefixes, both [ordinary UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/a483e9e6cbd595906af30beda3187c2663a1118c) and the [MTP release](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/tree/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d) passed CPU planning with FP32 and Q8 activations. Each reports chat and thinking support without tools. Both have 40 decoder blocks, 64.23 MiB of recurrent state and working buffers per session, and 40,960 bytes of FP32 KV per position.

The ordinary file plans 21,314.11 MiB of weights. The MTP file plans 21,280.11 MiB for its decoder alone. Its extra block includes a BF16 router and shared expert gate. Calling the [planner](../../src/Switchyard/Models/ModelConfig.cs) with `includePrediction: true` validated those tensors and raised the weight estimate to 21,785.47 MiB. The [CPU prediction benchmark](../guides/cli.md#compare-greedy-decoding-with-a-draft) also needs separate prediction KV and rollback state. The audited Coder UD-Q4_K_XL file has no such prediction block. In the [full Qwen3.6 run](../architecture/qwen35.md#full-model-check-on-windows), the head accepted 14 of 16 proposals but increased total inference time.

## NVFP4

[NVIDIA NVFP4](https://developer.nvidia.com/nvfp4) stores E2M1 values with an E4M3 scale per 16 values and an additional global scale. Native arithmetic requires compatible Blackwell or newer hardware. Switchyard decodes [self-contained GGML blocks](../architecture/k-quants.md) in software on CPU and in the [CUDA projection kernel](../../src/Switchyard/Cuda/Projection.cu). This path can run on the [RTX 3080](https://developer.nvidia.com/cuda/gpus) without native FP4 arithmetic.

[GGML type 40](https://github.com/ggml-org/llama.cpp/blob/master/ggml/include/ggml.h) holds four groups in 36 bytes per 64 values. That is 4.5 bits per weight before separate scales, the same block density as [Q4_K](../architecture/k-quants.md). The [converter](https://github.com/ggml-org/llama.cpp/blob/master/conversion/base.py) can also emit weight and input scales. The [loader](../../src/Switchyard/Gguf/Gguf.cs) rejects companion scales until both the projection and input scaling rules are supported. [Reference tests](../../tests/Switchyard.Tests/BlockQuantTests.cs) cover packed decoding, independent dot products, batching, invalid scales and companion rejection.

- Unsloth’s [Qwen3.6 NVFP4 checkpoint](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-NVFP4/tree/739af1e7aac320af1682ed1e0cce369af4c5265d) ships as six Safetensors shards. The [GGUF release](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/a483e9e6cbd595906af30beda3187c2663a1118c) offers MXFP4_MOE, whose 78 type-39 tensors use a different scale format. Planning still rejects MXFP4.
- [Muse Glimmer 1.5 30B NVFP4 GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF/tree/3fd47b689ebdc2e160b537717cae869a85e1811a) needs the unsupported `muse-glimmer` architecture. Its directory also contains 417 type-40 weights, 417 `.scale` tensors and 156 `.input_scale` tensors. Supporting the architecture alone would leave these external scales unresolved.

## Where Strata gains time

Two comparisons help separate the effects. These are published results from different hardware and models. Neither measures Switchyard.

| Test | llama.cpp | Strata | What the measurement captures |
| --- | ---: | ---: | --- |
| [RTX 3060 12 GB, hybrid Qwen3.6 UD-Q4_K_XL](https://github.com/Niko1221/Strata/blob/main/docs/QWEN36.md#aggregate-decode-speed-several-requests-at-once) | 41.1 tok/s | 64.0 tok/s | One request, 128 greedy tokens, wall time including prompt, five interleaved pairs, medians. Strata 0.1.45 had MTP off. llama.cpp used the best layer split from a sweep. |
| [V100 32 GB, Qwen3.8 Flash-Next Coder IQ1_M](https://github.com/christopherrobertbrooks-tech/strata-vs-llamacpp#results-round-2-fresh-prompts) | 41.7 tok/s | 60.4 without the MTP drafter, 98.0 with it | 4,096-token fresh prompts, 256 output tokens, streamed decode. All experts fit on the GPU. Strata 0.1.41 ran without its image reader. llama.cpp b11718 used normal offload. |

On the V100, the MTP configuration delivered 1.62× the rate of the run without that drafter. The latter still had `--spec 2`. The remaining 1.45× over llama.cpp cannot be assigned entirely to kernels. The hybrid result makes a gain without MTP plausible on a smaller card. [Current llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/moe-cache.md) can also handle expert selection inside a CUDA graph with pinned host weights and overlap CPU work on misses. Include that baseline in any new comparison.

The ranking can reverse at longer contexts. A [Qwen3.6 community test](https://github.com/Niko1221/Strata/issues/2464) on Strix Halo reported 67.2 versus 51.6 tok/s at 4K, then 6.4 versus 39.9 at 64K against a hardware-specific llama.cpp build. The thread identifies a graph that launched work for the configured context even on short prompts. Switchyard’s [CUDA attention](../../src/Switchyard/Cuda/CudaAttention.cs) sizes the grid from the live prefix. Preserve that property if graph coverage grows.

### What Switchyard now implements

See the [Windows measurements](../benchmarks/cuda-experts.md) for the costs and quality checks on our own models.

The original [cold Q6_K measurements](../benchmarks/coder-longform.md#host-expert-read-ahead-and-four-input-q6_k) put reading three expert matrices at 95.55 µs and multiplying them at 96.46 µs. Reusing weights across prompt tokens could reduce repeated reads. The following experiments need their own timing and quality checks.

1. **Reuse experts during prefill.** [Strata](https://github.com/Niko1221/Strata/blob/main/docs/DETAILS.md#how-it-works) streams experts through reusable GPU slots on long prompts. Switchyard now accepts batches through 512 tokens. Its [temporary slots](../../src/Switchyard/Cuda/CudaExpertStreaming.cs) use a `--cuda-prefill-mib` reservation inside the device budget. A host expert needs at least 16 uses in a prompt batch to qualify. Slots leave permanent weights in place. Compare 128, 256 and 512 tokens with and without streaming. Include transfer time and the loss of permanent residency in the comparison.
2. **Reduce routing and dispatch waits.** With `--cuda-graphs`, [expert graphs](../../src/Switchyard/Cuda/CudaGraphs.cs) can replay single-token operations with new descriptors for each selection. With `--cuda-routing`, the [device router](../../src/Switchyard/Cuda/CudaRouting.cs) handles fully resident layers under static placement. Compare each option separately and together, including the host handoff on mixed layers. [Strata’s staging of several activations in shared memory](https://github.com/Niko1221/Strata/blob/main/docs/EXPERTDEC.md) remains a separate experiment for [four-position expert tiles](../../src/Switchyard/Cuda/CudaGrouped.cs).
3. **Verify draft tokens.** The [greedy benchmark](../guides/cli.md#compare-greedy-decoding-with-a-draft) now supports `--lookup` on CPU or fixed CUDA placement for nonrecurrent models. For hybrid GGUFs with one trained prediction block, `--mtp` tests one proposal at a time on CPU. Both experiments compare generated IDs and the finish reason with ordinary greedy decoding. Compare wall time including prefill and verification.

### How much would history lookup buy?

This offline replay predates [live lookup](../../src/Switchyard/Benchmarks/DraftBenchmark.cs). It used the [ordered FP32 answers](../benchmarks/cuda-attention.md#end-to-end-checks) from the two 4K requests. The visible answer hashes matched the [read-ahead runs](../benchmarks/coder-cuda.csv). We tokenized the text again with the [Q6_K model’s tokenizer](../guides/mixed-precision.md#try-a-map). The input ID hashes matched the [recorded prompts](../benchmarks/coder-longform.csv). The visible output lengths matched the reported generation counts minus the stop token. Original generated token IDs were unavailable.

After the first visible token, find the longest suffix of 4 to 12 tokens that occurred earlier, preferring the most recent match. Propose up to three known following tokens. Count one target round for the matching prefix plus a correction or bonus, reserving one visible token for that step. With no match, emit one token in one round. The lookup sees only past tokens.

| Answer | Ordinary rounds | Search prompt only | Search prompt and prior output | Accepted / proposed, full history |
| --- | ---: | ---: | ---: | ---: |
| Presentation | 620 | 584 | 560 | 60 / 171 |
| Poker CLI | 1,979 | 1,953 | 1,832 | 147 / 351 |

Full-history lookup removed 9.7% and 7.4% of post-first-token rounds respectively. The replay measures reuse alone. The 57 presentation and 117 poker rounds with proposals must cost less than 2.05 and 2.26 ordinary steps on average to break even, assuming zero lookup overhead. File rewrites with long copied spans deserve a separate test.

For every experiment, use matching model hashes, budgets, token histories and cache state. Report first visible text, decode rate, time per passed task, expert bytes moved and quality regressions. Keep a separate free-generation test because a shorter wrong answer can look faster.
