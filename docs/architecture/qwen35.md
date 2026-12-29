# Qwen3.6 hybrid MoE on CPU

Switchyard runs the text decoder in compatible `qwen35moe` GGUFs with the `qwen35` pre-tokenizer. The [Qwen3.6-35B-A3B configuration](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/config.json) is the reference layout. The name of the [GGUF architecture](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen35moe.cpp) is shared across multiple Qwen releases. Check the actual file with `plan` before loading the weights.

```sh
model=models/Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf
switchyard plan "$model"
switchyard bench "$model" "The capital of France is" --max-tokens 8 --runs 1
switchyard run "$model" "Explain grouped-query attention." --chat --effort none
```

The [text adapter](../../src/Switchyard/Models/Qwen35/Qwen35Text.cs) supports raw prompts and recognizes a chat template with switchable thinking. When thinking is enabled, the opening `<think>` marker belongs to the prompt. An unrecognized template leaves raw completion available. This adapter accepts text only and has no function-call protocol.

## How a token moves through the model

The [planner](../../src/Switchyard/Models/ModelConfig.cs) subtracts `nextn_predict_layers` from `block_count` to find the decoder depth. A block uses full attention whenever its one-based index is a multiple of `full_attention_interval`. Qwen3.6-35B-A3B has 40 decoder blocks, with three recurrent blocks followed by one full-attention block in each group of four.

- **Recurrent blocks** use [Gated DeltaNet](../../src/Switchyard/Models/Qwen35/DeltaNet.cs). Each session keeps a causal convolution history and a matrix per value head. A token decays that memory, corrects the predicted value using the current key, then reads the updated matrix with its query. A per-head RMS normalization and SiLU gate precede the output projection.
- **Full-attention blocks** use [gated grouped-query attention](../../src/Switchyard/Models/Qwen35/Qwen35Architecture.cs). Every projected query head is followed by its own gate. After Q/K normalization, the rotary prefix uses split-half pairs. Text gives each positional axis the same index. The reference rotates 64 of 256 channels and shares two KV heads across 16 query heads. A sigmoid gate scales each attended channel before the output projection.
- **All blocks** add the attention or recurrent result to the residual stream, normalize again, then run [routed experts](moe.md) and one [shared expert](../../src/Switchyard/Models/Qwen35/SharedExpert.cs). The reference selects eight of 256 experts with renormalized top-k weights. A separate scalar sigmoid gates the shared SwiGLU branch. Its contribution is added to the routed sum before the second residual addition.

## State, limits and native prediction

Only the full-attention layers allocate KV history. For the reference layout, FP32 KV uses 40,960 bytes per position across the ten full-attention layers. FP16 halves this cost. The 30 recurrent layers use about 64.23 MiB of FP32 state and working buffers per session, independent of prompt length. All loaded weights, KV, recurrent state and additional inference scratch must fit in host memory.

Prefill advances one position at a time. Matrix and expert work can still use multiple CPU threads. The implementation rejects CUDA, Metal output, layer skipping and looping, expert sweeps, and external or lookup drafting for hybrid targets. Prefix caching is disabled because restoring KV alone cannot reconstruct the recurrent state.

The ordinary decoder skips any trailing prediction head. With a GGUF containing one full-vocabulary NextN block such as the [Unsloth MTP export](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/tree/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d), try the [native prediction benchmark](../../src/Switchyard/Runtime/Mtp.cs).

```sh
switchyard bench "$model" "The capital of France is" --mtp --max-tokens 16 --runs 1
```

This CPU experiment uses raw greedy generation. Its draft has separate KV. Verification keeps a second copy of the trunk's recurrent state so a rejected proposal can be rolled back. Compare measured total time and accepted proposals with regular decoding on the same prompt. A file without the NextN tensors supports ordinary decoding only.

## Full model check on Windows

We ran the [Unsloth Qwen3.6-35B-A3B MTP UD-Q4_K_XL file](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-MTP-GGUF/tree/5bc3e238d916f48a861bac2f8a1990a0e9b7e98d) on a Ryzen 7 5800X3D. The complete GGUF was 22,853,663,008 bytes, SHA-256 `55983c5a75a1ab969824077b3bb3de4146e82a9234072b48ad4e8f92ad3fe9f1`. Only the separate prediction benchmark loaded the NextN block.

Two 16-token greedy completions matched the text from [llama.cpp CPU build 13743](https://github.com/ggml-org/llama.cpp/releases/tag/b13743) after removing terminal line endings. The prompts were `The capital of France is` and `The first five prime numbers are`. Both engines used eight threads. Switchyard used packed weights and Q8 activations. This checks short decoded text only. Different tokenizations, logits and longer answers can diverge.

```sh
for prompt in "The capital of France is" "The first five prime numbers are"
do
  switchyard run "$model" "$prompt" --threads 8 --activations q8 --temperature 0 --max-tokens 16
  llama-completion -m "$model" -ngl 0 -t 8 -c 512 -n 16 --temp 0 --seed 42 \
    --no-conversation --no-display-prompt --no-warmup --simple-io -p "$prompt"
done
switchyard run "$model" "What is the capital of France? Give just the city name." \
  --chat --effort none --threads 8 --activations q8 --temperature 0 --max-tokens 24
switchyard bench "$model" "The first five prime numbers are" \
  --mtp --threads 8 --activations q8 --temperature 0 --max-tokens 32 --runs 2
```

The direct chat returned `Paris`. Both measured native prediction runs reproduced all 32 target IDs and the finish reason. Each accepted 14 of 16 proposals in 18 generation rounds. Ordinary greedy inference took 2.930 and 2.998 seconds. With prediction it took 3.245 and 3.244 seconds, **9.5% longer on average**. Times include prefill and exclude loading. The extra weights took 487 ms to load. This short prompt has a predictable answer. It cannot establish acceptance rates for other tasks.

The current verifier still advances the recurrent trunk twice in sequence. It shares work on the vocabulary projection and pays for the draft, state checkpoint and any discarded second position. The head added 505.36 MiB of packed weights, 4,096 bytes of FP32 KV per position and a 64.23 MiB recurrent backup. Leave `--mtp` off for ordinary inference.

## Reproduce the synthetic checks

Run from the repository root with the .NET 10 SDK. No external GGUF, GPU or llama.cpp installation is needed.

```sh
dotnet test -c Release --filter 'FullyQualifiedName~Qwen35Tests|FullyQualifiedName~DeltaNetTests|FullyQualifiedName~MtpTests'
```

The [deterministic FP32 fixture](../../tests/Switchyard.Tests/Qwen35Fixture.cs) writes a byte vocabulary, one recurrent block, one gated full-attention block and an optional NextN block. The [decoder tests](../../tests/Switchyard.Tests/Qwen35Tests.cs) check the planned byte counts, independent histories for interleaved sessions and 28 logits against a separate NumPy FP64 calculation. With the prompt `ABCADA`, greedy decoding produces `JFUG`. [DeltaNet tests](../../tests/Switchyard.Tests/DeltaNetTests.cs) check convolution, state updates and rollback. [MTP tests](../../tests/Switchyard.Tests/MtpTests.cs) compare greedy and predicted token IDs against a CPU capture from llama.cpp revision `a7309679` and force both accepted and rejected proposals.
