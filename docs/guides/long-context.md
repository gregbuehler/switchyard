# KV memory and long contexts

Keep the default `--kv-cache f32` for a numerical reference. Try `f16` or `q8` when attention history competes with weights for host memory. Both can change generated tokens. Smaller storage can cost time because workers expand history during each attention step.

## Plan the memory budget

After [building the CLI](examples.md#run-locally) and [downloading the Qwen3 fixture](examples.md#benchmark-qwen3-06b), compare the same model under a fixed prefix budget.

```sh
for kv in f32 f16 q8
do
  switchyard plan Qwen3-0.6B-Q8_0 --kv-cache "$kv" --prompt-cache-mib 128
done
```

Qwen3-0.6B uses 28 layers, 8 KV heads per layer and 128 channels per head. These figures cover one session's stored keys and values.

| Cache | Bytes per position | 2,048 | 8,192 | 16,384 | 32,768 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | 229,376 | 448 MiB | 1,792 MiB | 3,584 MiB | 7,168 MiB |
| FP16 | 114,688 | 224 MiB | 896 MiB | 1,792 MiB | 3,584 MiB |
| Q8 | 64,512 | 126 MiB | 504 MiB | 1,008 MiB | 2,016 MiB |

Count the prompt and requested output in the session budget. Add weights, scratch, object overhead and [retained pages](prompt-cache.md) outside the matching prefix. Count the shared prefix once. A 128 MiB prefix budget holds up to 2,080 Q8 positions on this model. The precision setting leaves the model's context limit unchanged.

For each token, Q8 stores a signed byte per channel and a four-byte scale per group of up to 32 channels. Keys and values have separate scales for each head. For a head width of `D`, the per-position cost in bytes is `2 × layers × KV heads × (D + 4 × ceil(D / 32))`. A partial group uses exactly the remaining channels.

The current token uses FP32 keys and values. Later queries read the rounded history, including within a prefill batch. Copying a prefix preserves the original codes and scales. `--activations q8` separately controls matrix inputs. CUDA weight placement can use Q8 history on the host. [Device attention](cuda.md#device-attention) with `--cuda-kv` supports FP32 and FP16 history. The host and device use the same storage precision.

## Bound attention scratch

`--tiled-attention` is an experimental host setting for `run`, `serve`, `plan` and `bench`. It works with all three history precisions and CUDA weight placement. Leave `--cuda-kv` and `--tuned` off.

```sh
prompt=$(python3 -c "print(' once' * 513)")
switchyard bench Qwen3-0.6B-Q8_0 "$prompt" --kv-cache q8 --activations q8 \
  --tiled-attention --prompt-cache 513 --profile --runs 2 --max-tokens 16
```

By default each worker keeps a score for every visible position in each active query. With the flag, [attention](../../src/Switchyard/Runtime/Attention.cs) processes up to 128 positions at a time. Each query tracks its largest score, the sum of exponentials relative to that score and a weighted sum of values. When a later block raises the maximum, both sums are rescaled together before adding the new block. Normalization happens after the last block. Up to 128 positions, the original algorithm runs unchanged. Beyond that point, floating-point rounding can change the result.

At 32,768 positions the score buffer for a worker handling two queries drops from 256 KiB to 1 KiB. KV storage and the number of positions attended stay the same.

## Measure attention at fixed lengths

Run this [synthetic check](../../tests/Switchyard.Tests/LongContextTests.cs) from the repository root. It needs no model files. Disabling tiered compilation keeps JIT transitions out of these short samples.

```sh
DOTNET_TieredCompilation=0 dotnet test -c Release \
  --filter FullyQualifiedName~LongContextTests --logger 'console;verbosity=detailed'
```

Each case uses one 128-channel KV head, two queries and a fixed random seed. After three warm-ups it reports the median of seven single-step attention timings, KV bytes, score bytes and relative L2 error. The first error compares with full FP32 attention. The second compares with full attention at the same cache precision. Model weights, tokenization, prefill and sampling are outside the timed region.

On an M1 Pro running .NET 10.0.6 these were the median timings in microseconds across three invocations. Tiling reduced score storage at all four lengths. Timing differences went both ways, so tiling remains opt-in.

| Positions | FP32 full | FP32 tiled | FP16 full | FP16 tiled | Q8 full | Q8 tiled |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 80.2 | 80.2 | 195.1 | 197.2 | 147.3 | 147.3 |
| 8,192 | 327.2 | 331.9 | 787.2 | 789.3 | 598.7 | 587.7 |
| 16,384 | 642.7 | 640.6 | 1,617.4 | 1,619.0 | 1,177.5 | 1,197.2 |
| 32,768 | 1,288.7 | 1,320.3 | 3,182.6 | 3,188.4 | 2,379.0 | 2,364.7 |

Against full FP32 attention, relative L2 error across the four lengths ranged from 0.017% to 0.020% for FP16 and from 0.398% to 0.420% for Q8. At fixed cache precision the largest relative L2 difference from tiling was below 0.000007. These figures describe a single attention output. A complete model can amplify small differences across layers and tokens.

## Measure a model with a warm prefix

```sh
prompt=$(python3 -c "print(' once' * 2048)")
for kv in f32 f16 q8
do
  DOTNET_TieredCompilation=0 switchyard bench Qwen3-0.6B-Q8_0 "$prompt" --kv-cache "$kv" \
    --activations q8 --threads 4 --prompt-cache 2048 --max-tokens 16 --runs 3 --profile
done
```

Check the printed warm-up length and cached count. With this fixture both should be 2,048. The timed runs read the retained KV pages directly. `Host KV` separates shared history from the private suffix allocation. Use `--prompt-cache 0` to time full prefill.

On the same M1 Pro, each timed run reused all 2,048 tokens and reproduced its own warm-up's 16 token IDs. The three precisions produced different continuations. The repeated word controls input length. Compare answer quality separately on representative prompts.
