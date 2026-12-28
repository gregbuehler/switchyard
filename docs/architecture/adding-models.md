# Add a model family

Start with one exact GGUF export. Record its revision, digest and reference implementation. A model name, parameter count or filename is insufficient to choose an execution path. `switchyard inspect FILE` reads the architecture ID, tokenizer metadata and tensor types even for an unregistered family.

## Decide what needs to change

| Observed difference | Where to work |
| --- | --- |
| A different quantization of an existing type | Test the existing loader and kernels. A new tensor encoding needs checked size calculations, row decoding and numerical tests. |
| New template, same tokenizer and weights | Bind a conversation adapter through [ModelText](../../src/Switchyard/Chat/ChatTemplate.cs). Keep unsupported templates raw-only. |
| Different tokenizer or special-token rules | Implement [ITokenizer](../../src/Switchyard/Models/ITokenizer.cs) and test its incremental decoder against the reference. |
| Different GGUF ID or layer tensor names, same math | Register a [ModelArchitecture](../../src/Switchyard/Models/ModelArchitecture.cs) and bind [LayerTensors](../../src/Switchyard/Models/LayerTensors.cs). |
| Different attention, residual, activation or routing math | Implement that operation in the CPU path first. Verify batch, single-token and cache behavior independently before enabling a backend. |

The current transformer uses pre-normalization, full-width unscaled rotary embedding, equal key/value head widths, causal grouped-query attention and a gated SiLU feed-forward block. All layers in one model share dimensions and either use dense weights or normalized top-k routing over separate gate, up and down expert matrices. Tied output embeddings are supported.

For a candidate such as a DeepSeek export, check for latent attention, shared experts, per-layer changes in routing and alternative scoring or scaling. An export with any unsupported operation needs corresponding math, memory accounting and validation. Registering an alias for a familiar family could yield plausible but incorrect output. The [support table](../../README.md#compatibility) lists only implemented families.

[Granite](granite.md) illustrates how to reuse the expert scheduler with a different pre-tokenizer, rotary layout and per-expert width convention. Use `ModelArchitecture.ReadScales` for architecture-specific embedding, attention, residual and logit factors. Check the same math in serial execution, batched prefill and draft verification.

## Register a compatible decoder

The [offline example](../../tests/Switchyard.Tests/ArchitectureTests.cs) registers a synthetic family in one loader. It combines split-half rotation, no head normalization, a renamed query projection and a SentencePiece chat adapter. It also checks the rejection paths. Run it with `dotnet test -c Release --filter FullyQualifiedName~ArchitectureTests`.

1. Add a definition under [Models](../../src/Switchyard/Models). Use the exact `general.architecture` value. Choose adjacent or split-half RoPE, whether to normalize Q/K heads, the head dimension policy, and dense or routed feed-forward weights. Start with a loader-scoped `ModelCatalog` in tests. Register validated families once in `ModelCatalog.BuiltIn`.
2. Check the metadata in [ModelConfig](../../src/Switchyard/Models/ModelConfig.cs). Keep unsupported layouts explicit. Validate dimensions, divisibility, scale values, expert counts and context before allocating weights.
3. Reuse `LayerTensors.Standard` when possible. For a naming difference, bind from the standard descriptors and change only the affected fields. Matrix shapes use GGUF column, row and optional expert order. The same descriptor controls accounting, model load, expert maps, router identity and CUDA preview.
4. Supply a `TextProfile` that checks the tokenizer model and pre-tokenizer and creates a tokenizer plus an optional chat adapter. Implement `IChatTemplate` for prompt rendering and sampling defaults, and `IChatTurn` for per-response parsing. The [Qwen adapter](../../src/Switchyard/Models/Qwen/QwenChat.cs) is one example. Do not execute a template as arbitrary code.
5. Expose thinking, tools, numeric masks and continuation reuse only after verifying their token-level rules. A template can reuse generated KV when replaying history preserves the assistant prefix. Test a changed history, cancellation and a cache-key mismatch.
6. Keep family dispatch outside the inner loop. Use dimensions and operation requirements for device eligibility. If a kernel cannot implement an operation, reject the requested mode or provide a tested CPU path.

## Evidence for a support claim

- A generated offline fixture exercises the tensor directory, malformed metadata and actual inference. Verify `plan` against allocations including tied heads and expert slices.
- A pinned real model has reference prompt bytes, token IDs, special tokens and at least one independent numerical comparison. Compare at identical prefixes and record tolerances. For MoE, check expert IDs and normalized weights.
- Compare serial and batched prefill, a fresh prefix and a cached continuation, and the scalar and optimized paths. Test partial residency separately if advertised.
- For chat, compare local generation with JSON and streaming responses, usage, end tokens and failure behavior. Add tool-history and reasoning cases only for supported features.
- Document the tested model and limitations. Keep large weights and private prompts out of source control. See the [benchmark protocol](../benchmarks/methodology.md).
