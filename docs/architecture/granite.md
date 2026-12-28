# Granite 3.1 MoE

[Granite 3.1 1B-A400M Instruct](../benchmarks/methodology.md#reference-artifacts) offers a small routed model for testing the full CPU path. It selects eight of 32 experts in each of 24 layers. Its Q4_K_M GGUF loads about 782 MiB of packed weights including 697.5 MiB of routed weights.

```sh
model=models/granite-3.1-1b-a400m-instruct-Q4_K_M.gguf
curl -fL --create-dirs -o "$model" \
  https://huggingface.co/bartowski/granite-3.1-1b-a400m-instruct-GGUF/resolve/940d2e1f9f65330615c7c8e980e6c5ac73d3360c/granite-3.1-1b-a400m-instruct-Q4_K_M.gguf
switchyard plan "$model"
switchyard run "$model" --chat
```

## How it differs from Qwen3MoE

The [Granite registration](../../src/Switchyard/Models/Granite/GraniteArchitecture.cs) shares [expert scheduling](moe.md) and normalized top-k routing. It reads `feed_forward_length` as the width of **one** expert when the explicit expert width is absent. The reference file uses 512 channels per expert.

| Operation | Reference GGUF behavior |
| --- | --- |
| Text | GPT-2 byte BPE with the Refact split, isolated digits and no NFC normalization |
| Embedding | Multiply by 12 before the first block |
| Attention | Adjacent-pair RoPE, no per-head Q/K norm, scores scaled by 1/64 |
| Residual | Multiply each attention and expert branch by 0.22 before addition |
| Output | Divide the final logits by 6 |

The loader reads these factors from GGUF metadata. The direct chat template accepts one optional system or developer instruction and alternating user and assistant messages. It uses the template's default system message when omitted. Sampling defaults to greedy. Unsupported templates retain raw completion. Missing byte tokens cause an explicit input error. This adapter does not implement Granite tools, document controls, thinking, shared experts or device KV.

## Regression checks

```sh
SWITCHYARD_GRANITE_GGUF="$model" dotnet test -c Release --filter FullyQualifiedName~GraniteTests
```

The [generated fixture](../../tests/Switchyard.Tests/GraniteTests.cs) checks metadata, role rendering, cached and serial execution without a download. The full model test compares against a [CPU capture](../../tests/peer/granite.json) from llama.cpp b13729. To regenerate it, add `-DGRANITE` to the [peer build](../benchmarks/correctness.md#independent-numerical-check) and pass this GGUF to the executable.

On Apple silicon with Q8 activations and FP32 KV, all 54 prompt IDs and all 16 greedy next-token decisions matched. Of 3,072 expert selections, 3,045 overlapped and 372 of 384 first choices matched. Logit RMS error on the peer's top candidates was 0.323, with a maximum absolute error of 0.834. These numbers cover the single captured C# prompt.
