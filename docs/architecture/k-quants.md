# Packed GGUF weights

A GGUF can mix encodings. For example, a file labeled `Q4_K_M` can include Q6_K and F32 tensors. Switchyard reads each tensor's actual type and validates that every row contains whole blocks before allocating weights.

| GGML type | ID | Weights per block | Bytes per block | Bits per weight including scales |
| --- | ---: | ---: | ---: | ---: |
| F32 | 0 | 1 | 4 | 32 |
| F16 | 1 | 1 | 2 | 16 |
| Q4_0 | 2 | 32 | 18 | 4.5 |
| Q4_1 | 3 | 32 | 20 | 5 |
| Q8_0 | 8 | 32 | 34 | 8.5 |
| Q2_K | 10 | 256 | 84 | 2.625 |
| Q3_K | 11 | 256 | 110 | 3.4375 |
| Q4_K | 12 | 256 | 144 | 4.5 |
| Q5_K | 13 | 256 | 176 | 5.5 |
| Q6_K | 14 | 256 | 210 | 6.5625 |
| IQ4_NL | 20 | 32 | 18 | 4.5 |
| IQ4_XS | 23 | 256 | 136 | 4.25 |
| BF16 | 30 | 1 | 2 | 16 |
| NVFP4 | 40 | 64 | 36 | 4.5 |

[Q4_0 and Q4_1](https://github.com/ggml-org/llama.cpp/blob/a7309679fed956cbe27856a5e013835b8c658db5/ggml/src/ggml-quants.c#L462-L501) store channels 0–15 in the low nibbles and 16–31 in the high nibbles. Q4_0 subtracts eight from each code before applying the FP16 scale. Q4_1 multiplies the unsigned code by its scale and adds the stored FP16 minimum. Q2_K uses a pair of four-bit coefficients per 16 channels. One multiplies the two-bit values, the other supplies the offset.

IQ4_NL and IQ4_XS map nibbles through the same [nonlinear signed codebook](https://github.com/ggml-org/llama.cpp/blob/a7309679fed956cbe27856a5e013835b8c658db5/ggml/src/ggml-common.h). IQ4_NL stores one FP16 scale per 32 weights. IQ4_XS shares an FP16 scale across 256 weights and stores one signed six-bit multiplier per 32. The [CPU decoder](../../src/Switchyard/Cpu/BlockQuant.cs) works on 16 channels at a time.

**NVFP4 scope.** [GGML type 40](https://github.com/ggml-org/llama.cpp/blob/a7309679fed956cbe27856a5e013835b8c658db5/ggml/src/ggml-quants.c) stores four unsigned E4M3 scales followed by four groups of 16 E2M1 values. Switchyard supports self-contained blocks and rejects invalid scales. Some [converters](https://github.com/ggml-org/llama.cpp/blob/a7309679fed956cbe27856a5e013835b8c658db5/conversion/base.py) also emit per-tensor or per-expert `.scale` or `.input_scale` companions. Switchyard rejects those exports because the block data alone cannot establish the required projection and input scaling. Type 39 MXFP4 uses a different encoding.

Q3_K stores 32 high-bit masks, 64 bytes of two-bit codes, 12 bytes of packed scale codes and one FP16 multiplier. A clear mask bit subtracts four from the low code. Each group of 16 weights has a six-bit scale biased by 32. The [GGML reference](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c#L1175) defines the packing order.

The [loader](../../src/Switchyard/Gguf/Gguf.cs) validates the entire extent of each selected expert tensor in 64-bit arithmetic. It reads one matrix per expert from the third axis. This avoids a single managed allocation for the whole stack of experts. Individual matrices must still fit in managed arrays.

## CPU execution

```sh
model=models/Qwen3-0.6B-Q4_K_M.gguf
switchyard plan "$model"
switchyard bench "$model" "Once upon a time" --threads 4 --max-tokens 16
switchyard bench "$model" "Once upon a time" --threads 4 --max-tokens 16 --activations q8
```

- The default keeps weights packed and expands one row at a time into a reusable FP32 buffer per worker. The dot product uses the same order as `--weights f32`, which expands the entire model at load time. Embedding lookup only expands the selected row.
- F16 and BF16 matrices keep their two-byte elements. Router and normalization tensors read as FP32. With `--activations q8`, each packed projection needs a multiple of 32 input channels. For 16-bit floating-point matrices the CPU reconstructs the rounded input once per worker and uses FP32 dot products.
- With `--activations q8`, the [CPU kernels](../../src/Switchyard/Cpu/KQuant.cs) unpack signed or affine weights in registers and compute integer dot products with ARM dot-product instructions, AVX2 or a scalar fallback. The input uses Switchyard's existing signed codes with one FP32 scale per 32 values. Supported SIMD paths share unpacking across four prompt positions. K-quant weights stay in their original file layout.
- `--metal-output` still requires Q8_0 vocabulary weights. A K-quantized vocabulary projection is rejected.

The [format tests](../../tests/Switchyard.Tests/BlockQuantTests.cs) compare 768 decoded values per format with little-endian FP32 data from [GGML a7309679](https://github.com/ggml-org/llama.cpp/tree/a7309679fed956cbe27856a5e013835b8c658db5). They cover F16, BF16, Q4_0, Q4_1, Q2_K, IQ4_NL, IQ4_XS and NVFP4, expert slices, invalid scales and mixed projection batches. The reference library runs only when generating the expected hashes.

The complete [Unsloth Qwen3-0.6B UD-Q4_K_XL](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/blob/50968a4468ef4233ed78cd7c3de230dd1d61a56b/Qwen3-0.6B-UD-Q4_K_XL.gguf) file contains IQ4_XS alongside F32 and Q4_K through Q6_K. SHA-256 was `ed2dd561f8aa5651cfb198be583269779e26ca6e28c40dba94fc2da4432bde2a`. On an M1 Pro, greedy chat with thinking disabled answered “What is the capital of France?” with “The capital of France is **Paris**.” using both FP32 and Q8 activations.

### Using CPU bandwidth

K-quant scales use the same binary16-to-FP32 table as Q8_0. All 65,536 bit patterns fit in a single 256 KiB table shared across models. Each projection reads packed scale codes directly. The [kernel tests](../../tests/Switchyard.Tests/KQuantTests.cs) compare the converted bits with the runtime conversion for every encoding.

On Arm64 with dot-product instructions, the [NEON kernel](../../src/Switchyard/Cpu/KQuantNeon.cs) scores four consecutive Q4_K or Q6_K groups at a time. For Q4_K groups with nonzero minima it combines both half-dots as integers before reducing. When a minimum is zero it keeps the two products separate to match FP32 rounding. Q6_K always needs both sums because each half has its own signed scale. When four prompt positions share weights, each vector lane instead follows one position through the groups. For Q4_K, one 32-byte slice yields two groups of weights for all four positions. The general batched path also covers Q3_K and Q5_K.

On AVX2, Q4_K and Q5_K can use unsigned weight codes with signed activations. Single-position, two-position and four-position Q6_K kernels share a half-block unpacker. It consumes four weight vectors before decoding the next four. For inputs up to 8,192 channels, precomputed bias corrections occupy at most 2 KiB per activation. Wider inputs keep the general implementation. Both architectures preserve the order of FP32 additions and the original GGUF layout. See the [bandwidth measurements](../benchmarks/cpu-bandwidth.md) and the [long-prompt comparison](../benchmarks/packed-projections.md) for coverage and reproduction steps.

When eight or more positions share a Q4_K matrix, the [eight-position kernel](../../src/Switchyard/Cpu/KQuantOctet.cs) transposes groups of four Q8 codes once before assigning row ranges to workers. Each AVX2 lane follows one position. A broadcast supplies four weights to all eight positions. Each 16-bit partial holds at most 16 products, bounded by 16 × 15 × 128 = 30,720. The kernel widens before the final addition, handles zero minima with separately rounded half-products and accumulates groups in order. It uses the existing four-, two- and one-position paths for the tail.

### AVX2 projection measurements

The [AVX2 path](../../src/Switchyard/Cpu/KQuantAvx.cs) processes all eight 32-value groups of one 256-weight block together. Q4_K and Q5_K reuse the sum of each activation group's signed codes for every row and every projection sharing that input. Q3_K and Q6_K remove their code biases before reducing the two halves with separate scales. The largest possible pair magnitude is 2 × 63 × 128 = 16,128, which fits in the signed 16-bit intermediate. Final additions preserve the scalar order, including in the four-position kernel.

On a Ryzen 7 5800X3D running Windows, one thread multiplied a synthetic 768-row, 2,048-column matrix using Q8 activations. Times are median microseconds per call across seven windows of ten calls after 16 warm-ups, with input quantization and packing outside the timer. The baseline is [`10c9788`](https://github.com/gregbuehler/switchyard/tree/10c9788). The four-position column measures all four positions together. These timings isolate matrix multiplication and exclude model loading, routing, attention and sampling.

| Type | One position, baseline → new | Speedup | Four positions, baseline → new | Speedup |
| --- | ---: | ---: | ---: | ---: |
| Q4_K | 419.8 → 205.1 µs | 2.05× | 913.6 → 567.2 µs | 1.61× |
| Q5_K | 467.4 → 215.0 µs | 2.17× | 918.3 → 303.2 µs | 3.03× |
| Q6_K | 664.5 → 130.7 µs | 5.08× | 844.7 → 384.7 µs | 2.20× |

Single and batched outputs matched the scalar evaluator and the earlier AVX2 implementation exactly at widths 256, 512, 768 and 2,048. The [kernel tests](../../tests/Switchyard.Tests/KQuantTests.cs) exercise signed activation extremes, zero minima, several consecutive blocks and irregular row counts. Run `dotnet test -c Release --filter FullyQualifiedName~KQuantTests` on x64 with AVX2 enabled to exercise both AVX2 paths.

## Verification

The [offline tests](../../tests/Switchyard.Tests/KQuantTests.cs) compare all 768 decoded floats per format with frozen results from [ggml's reference dequantizers](https://github.com/ggml-org/llama.cpp/blob/b13729/ggml/src/ggml-quants.c). They exercise expert offsets, truncation, row alignment, mixed projections, independent dot products, uneven batches and scalar execution. The tests and engine have no llama.cpp dependency.

The following runs used [Unsloth Qwen3-0.6B GGUFs](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/tree/50968a4468ef4233ed78cd7c3de230dd1d61a56b), .NET 10 Release, four M1 Pro CPU threads, FP32 KV and the raw prompt above. We hashed the FP32 logits for all 151,936 vocabulary entries in order at each of 16 greedy steps. For each file, packed and expanded weights matched exactly with FP32 activations. Batch sizes 1 and 32 matched exactly with Q8 activations. The table shows the first 16 hexadecimal digits of each SHA-256 digest. These are same-host comparisons. CPU architecture, runtime and quantization can affect the result.

| File suffix | Packed weights, MiB | FP32 activations | Q8 activations |
| --- | ---: | --- | --- |
| Q4_K_M | 372.65 | `B99298BBDEB6CD24` | `2D7B35BACE0999B2` |
| Q5_K_M | 418.15 | `6E003D873C23A16E` | `D4E4CA1256B350AB` |
| Q6_K | 466.50 | `502A7CDC6E979B2F` | `46CA6DF42A081171` |
| UD-Q4_K_XL | 380.92 | `54B054D2FA69F268` | `109EDDBB9E5D2B70` |

The [llama.cpp b13729 CPU build](https://github.com/ggml-org/llama.cpp/releases/tag/b13729) tokenized this prompt identically. Q5_K_M produced the same text over the first 12 greedy tokens. Q4_K_M diverged on token five (`1` versus `3`) and Q6_K on token three (` were` versus ` was`). Both engines placed the two candidates first and second at each divergence. Switchyard and [ggml's Q8_K activation quantizer](https://github.com/ggml-org/llama.cpp/blob/b13729/ggml/src/ggml-quants.c) use different group widths. Further work is needed to isolate the effect of activation rounding from differences in other kernels.
