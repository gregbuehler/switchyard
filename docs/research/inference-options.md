# Inference experiments

This is a research note. Proposed flags illustrate designs. Use the [CLI reference](../guides/cli.md#inference-controls) for implemented options.

**Status.** With no options, Switchyard visits every layer and decodes one token at a time. [CPU benchmarks](../guides/examples.md#benchmark-qwen3-06b) default to Qwen3-0.6B and support `--skip-layers`, `--loop-layers` and `--iterations` on dense Qwen3 and Llama models. The [draft benchmark](#multi-token-prediction-and-external-drafts) checks history lookup, external model and native MTP proposals against greedy target decoding. [Native expert routing](../architecture/moe.md) is available on supported Qwen3MoE models. Reduced routing, layer collapse and speculative serving remain proposals.

The **target** is the model whose answers the caller wants. A **draft** is a cheaper way to guess upcoming tokens. The target checks those guesses before they can affect output. Placement decides where each operation runs. Keep these three decisions independent.

The optional [mixed-precision expert map](../guides/mixed-precision.md) changes the target's stored weights. Evaluate it under a distinct model ID with the original activation and KV settings.

## What changes the answer?

For a model that normally selects eight experts per layer, consider two benchmarks.

```sh
switchyard bench coder --experts 6
switchyard bench coder --speculative self --draft-experts 6
```

The first benchmark runs six experts throughout. The second drafts with six and verifies with all eight. Only the second is eligible for a speed comparison at unchanged target quality.

| Control | Default | Effect |
| --- | --- | --- |
| `--experts K` | Native top-k | Change the target's routed expert count. |
| `--skip-layers 22,23` | Empty | Remove whole target blocks from prefill and decode. |
| `--loop-layers 22-24 --iterations 2` | One pass | Repeat a target block range with smaller residual updates. |
| `--speculative MODE` | `off` | Choose `self` or `resident` to draft with the same weights. |
| `--draft-experts K` | Half the native top-k, rounded up, when drafting | Limit the routed experts used for each proposal. |
| `--draft-tokens N` | 3 for lookup, 2 for an external model, 1 for MTP | Propose at most N tokens per verification round. |

Initially allow either one target modification or verified drafting against the original target. Reject combinations outside that scope. A change to target behavior requires an explicit choice. Automatic placement and `tune` preserve the selected target, even when a memory budget is tight.

## Compile a plan before loading weights

Build an ordered list of block operations referencing the model's original layer IDs and tensor storage. An ordinary plan visits each block once. A skip omits operations. A loop wraps a range in a repeat operation and reserves scratch space for its input. The same plan drives prefill and decode.

- **Validate.** Layer IDs are zero-based, ranges inclusive. Reject missing layers, duplicates, reversed ranges, skipping every layer, iterations below two, and `--iterations` without a loop. A loop defaults to two total passes. Require positive draft lengths and reject draft options when speculation is off.
- **Check the adapter.** Start with the dense and MoE decoder blocks described in the [runtime design](../architecture/runtime.md#model-support). Enable expert controls only for supported top-k MoE routers. Require `1 ≤ K < native k` for a reduction. Reject unsupported architectures or an infeasible explicit plan before allocating weights.
- **Budget.** Count each distinct weight once. Include active KV caches, loop scratch, draft state, batched verification buffers, and any extra staging. Preview host and device peaks with `plan`. Report the limiting allocation if the plan cannot fit.
- **Identify.** Record the artifact digest, ordered operations, routing, loop and cache policies, precision, and backend settings alongside benchmark results. Include the effective target plan in the [prefix cache key](../architecture/runtime.md#from-a-request-to-a-token). Keep draft state private to its session.

## Change the target deliberately

### Fewer routed experts

Score the full router, retain the highest K scores with the adapter's tie policy, and renormalize the retained probabilities for Qwen3. Keep any shared experts intact. Weight placement never influences this ranking.

For the [reference Coder GGUF](../architecture/runtime.md#which-work-to-move-for-this-model), going from eight to six changes logical expert reads from 972 to 729 MiB per decode step. Any expert can still be selected, so the full weight inventory remains necessary. Compare a fixed K before investing in dynamic skipping. [Controlled expert-skipping study](https://arxiv.org/abs/2610.28369)

### Skip a block

Pass the residual stream unchanged across a skipped block. Omit its attention, feed-forward computation, and KV storage. Exclude its unshared weights from the load plan. For example, skipping four of Coder's 48 blocks removes about 1.27 GiB of packed expert weights and 81 MiB of logical expert reads per token. These estimates exclude attention and runtime overhead.

Rank candidate blocks on calibration prompts by the cosine distance between their inputs and outputs. Test each removal alone, then evaluate the combined plan on held-out prompts. Similar activations can still hide a loss of coding or reasoning ability. [ShortGPT](https://aclanthology.org/2025.findings-acl.1035/) · [Limits of layer pruning](https://arxiv.org/abs/2602.01997)

### Repeat a block range

For R total passes through a range F, start with the incoming hidden state x. On each pass use `x ← x + (F(x) − x) / R`. Apply the update to the whole range. Reuse the weights and recompute the routes. Two passes through layers 22–24 of a 48-layer model take 51 block executions per token. Evaluate quality per unit of time.

Start with a token-at-a-time reference. Each pass reads the same committed history at the same token position and computes its own current keys and values. Retain the first pass's KV entries for future tokens and discard later temporary entries. Advance history once. Require chunked prefill to match this policy at identical prefixes. [Training-Free Looped Transformers](https://arxiv.org/html/2605.23872v1)

### Collapse layers offline

Layer collapse combines parameters and produces a different model. Treat it as an offline conversion experiment. Write a separate GGUF and record the source digest, merge recipe, calibration data identifier, and output encoding. Compare with simply skipping the same number of blocks and with a requantized control. Start with compatible dense layers. MoE expert IDs in adjacent layers have no guaranteed correspondence. [LaCo](https://aclanthology.org/2024.findings-emnlp.372/)

## Verify a cheaper draft

### Multi-token prediction and external drafts

**Native multi-token prediction (MTP)** uses additional trained weights. [Gloeckle et al.](https://arxiv.org/abs/2404.19737) train independent heads for future positions on a shared trunk. [DeepSeek-V3, section 2.2](https://arxiv.org/html/2412.19437v1) chains prediction modules so later guesses depend on earlier ones. Taking the top four logits from an ordinary head would give four alternatives for the same next token. None of the four [Qwen3 Q8_0 files tested here](../benchmarks/archive/qwen-quality.md) contains additional prediction modules.

The [implemented benchmark](../../src/Switchyard/Benchmarks/DraftBenchmark.cs) warms both paths and alternates which runs first. It compares every generated ID, including EOS, and the finish reason on every pair. A mismatch fails the benchmark and reports the length of the matching prefix. This check matters because even a different floating-point reduction order can change a close decision.

**History lookup.** In `bench` and raw local `run`, the [lookup cursor](../../src/Switchyard/Runtime/SpeculativeDecoding.cs) indexes four-token suffixes as soon as a following ID is known. After the first sample, search the prompt and already committed output for the longest matching suffix of 4 to 12 IDs. Break ties in favor of the most recent occurrence. Propose only known continuations, at most three by default. A miss costs one normal target step. See the [offline reuse estimates](unsloth-and-strata.md#how-much-would-history-lookup-buy) for why copying and free generation deserve separate tests.

**External model.** `bench TARGET --draft-model DRAFT --draft-tokens 2` runs two CPU models with matching token IDs, types and end markers. Both begin with the target's prompt IDs. The draft has its own KV and advances through the accepted prefix and any correction or bonus. See the [batched control](../benchmarks/archive/prefill.md#draft-verification) and [earlier two-model experiment](../benchmarks/archive/qwen-quality.md#greedy-draft-experiment).

For both, the [target verifier](../../src/Switchyard/Runtime/GenerationSession.cs) scores the previous sample and tentative IDs in [causal batches](../../src/Switchyard/Runtime/BatchForward.cs) of at most eight positions or the configured batch size, whichever is smaller. Commit a correction at the first mismatch or a bonus after a full match if room remains. Stop immediately at EOS, an output limit or a text stop. Later KV writes overwrite rejected rows. With CUDA lookup, a batch ends at the device KV window boundary so each token uses its ordinary attention backend. On rejection the device mirror retains only the committed rows owned by this session.

**Native prediction.** `bench TARGET --mtp` requires a `qwen35moe` GGUF with one appended full-vocabulary NextN layer. The [CPU implementation](../../src/Switchyard/Runtime/Mtp.cs) follows the [Qwen 3.5 MoE prediction graph](https://github.com/ggml-org/llama.cpp/blob/a7309679fed956cbe27856a5e013835b8c658db5/src/models/qwen35moe.cpp#L589). At position p, normalize the embedding of the actual ID at p and the target's post-normalization hidden row from p−1, starting with zeros. Concatenate them in that order, project through `eh_proj`, and run a full-attention MoE block with independent KV. Prompt priming interleaves these steps with target prefill, retaining just the prior hidden row. Explicit embedding and output overrides are used when present. Otherwise the prediction layer shares the target matrices.

The first sample comes from the target. With at least two output slots left, predict one ID. Run the two target trunk positions in order, checkpointing the recurrent matrices, convolution histories and first hidden row before the tentative position. Project both vocabulary rows together. A mismatch restores the checkpoint and commits the target correction. A match commits the proposed ID and, unless generation stopped, the target bonus. The prediction cache consumes only committed inputs before the next proposal. [Regression tests](../../tests/Switchyard.Tests/MtpTests.cs) compare 48 target IDs, 47 prediction IDs and 12 prediction logits with an [independent CPU reference](../../tests/peer/mtp.c) on a tiny deterministic GGUF. This measures arithmetic and rollback separately from useful production acceptance rates.

**Timing.** Total time includes session setup, prompt processing, drafting, verification and repair after weight loading. Draft time includes lookup indexing or draft priming. Verification time covers target generation, with separate timings for proposal rounds and single steps in lookup and MTP. Count all proposed IDs, including discarded suffixes, and include corrections and bonuses in committed tokens per round. The [CLI guide](../guides/cli.md#compare-greedy-decoding-with-a-draft) covers benchmark comparisons and streaming with local lookup.

**Adaptive lookup.** `--adaptive-lookup` divides suffix matches into lengths 4–5, 6–8 and 9–12. The [controller](../../src/Switchyard/Runtime/LookupController.cs) estimates the time per ordinary decode step using a moving average with weight 1/8 on each new sample. It excludes the first prompt-derived token and the time spent writing to the console. Once a single-step estimate exists, each group compares four verification rounds against the estimated cost of generating the same number of committed tokens one at a time. A slower group skips 8 matching opportunities, then retries. Repeated losses double the pause up to 32 matches. A profitable window clears the backoff. The controller resets for each request. Timing affects proposal decisions. All tokens still pass through the same greedy target.

### Proposed MoE drafts

Both modes share immutable weights with the target and use a smaller top-k during drafting. Each path prefills its own KV cache once per request because reduced routing changes hidden states. Include both prefills in startup latency.

- **`self`** ranks all experts and can execute them on either device. Later, compare skipping selected feed-forward sublayers in the draft while keeping attention. [Draft & Verify](https://arxiv.org/abs/2309.08168) · [RIVET](https://arxiv.org/html/2612.01990v1)
- **`resident`** ranks only experts in a fixed GPU-resident set for each layer. Require enough resident experts in every routed layer and a device path for the remaining draft operations. Pin that set during a round. The target still ranks all experts and runs misses, including on CPU. [SpecMoE](https://arxiv.org/html/2604.10152v1)

### One verification round

1. Start both paths at the same committed token prefix. Save the current KV lengths for rollback.
2. Draft up to N tokens, bounded by the remaining context and output allowance. Stop proposing at EOS. Evaluate the candidates together under causal attention with the full target. Use its prefix logits for the first candidate and the preceding position's logits for each subsequent one.
3. Accept matching greedy tokens in order. At the first mismatch, commit the target's choice and discard the remaining guesses. If all match, emit one more target token when limits permit. Apply EOS, stop strings, and length limits in order, including inside a round.
4. Trim tentative KV entries to the accepted prefix. Advance both paths through any committed correction or extra token before drafting again. On cancellation discard tentative state. Only committed tokens enter the text decoder, tool parser, usage totals, or response stream.

For example, if the draft proposes `A B C` and the target chooses `A X`, the client sees `A X`. The next round starts from the prefix ending in `X`. Neither cache may retain state for `B C`.

Use ordinary target decoding for sampled requests until probability-correct verification is tested. For target distribution p and actual draft distribution q after sampling controls, accept a proposed token t with probability `min(1, p(t)/q(t))`. On rejection sample from normalized `max(p − q, 0)`. After full acceptance sample the extra token from p. The guarantee concerns the output distribution. Random draws and seeded text can differ. [Speculative decoding, Algorithm 1](https://proceedings.mlr.press/v202/leviathan23a.html)

### When it pays

Compare wall time per committed token against ordinary decode. Include drafting, verification, and both caches' repair costs. For example, if ordinary decode costs 40 ms per token, a round that commits three tokens must take less than 120 ms to win. Count the union of experts touched during verification. Even perfect acceptance can lose when each candidate needs different host weights. Compare whole-request latency as well, especially on short tool returns. [DraftExpert](https://arxiv.org/abs/2607.24434) studies this cost with a trained drafter. Switchyard's initial experiments reuse existing weights.

Keep the [CLI controls](../guides/cli.md#inference-controls) opt-in and apply the [evaluation checks](../roadmap.md#optional-inference-experiments) before recommending a configuration.
