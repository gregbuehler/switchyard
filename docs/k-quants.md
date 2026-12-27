# Packed K-quants

A GGUF can mix encodings. For example, a file labeled `Q4_K_M` can include Q6_K and F32 tensors. Switchyard reads each tensor's actual type and validates that every row contains whole blocks before allocating weights.

| GGML type | ID | Weights per block | Bytes per block | Bits per weight including scales |
| --- | ---: | ---: | ---: | ---: |
| Q4_K | 12 | 256 | 144 | 4.5 |
| Q5_K | 13 | 256 | 176 | 5.5 |
| Q6_K | 14 | 256 | 210 | 6.5625 |

The [loader](../src/Switchyard/Gguf.cs) validates the entire extent of each selected expert tensor in 64-bit arithmetic. It reads one matrix per expert from the third axis. This avoids a single managed allocation for the whole stack of experts. Individual matrices must still fit in managed arrays.

## CPU execution

```sh
model=models/Qwen3-0.6B-Q4_K_M.gguf
switchyard plan "$model"
switchyard bench "$model" "Once upon a time" --threads 4 --max-tokens 16
switchyard bench "$model" "Once upon a time" --threads 4 --max-tokens 16 --activations q8
```

- The default keeps weights packed and expands one row at a time into a reusable FP32 buffer per worker. The dot product uses the same order as `--weights f32`, which expands the entire model at load time. Embedding lookup only expands the selected row.
- With `--activations q8`, the [CPU kernels](../src/Switchyard/KQuant.cs) unpack signed or affine weights in registers and compute integer dot products with ARM dot-product instructions, AVX2 or a scalar fallback. The input uses Switchyard's existing signed codes with one FP32 scale per 32 values. Supported SIMD paths share unpacking across four prompt positions. K-quant weights stay in their original file layout.
- `--metal-output` still requires Q8_0 vocabulary weights. A K-quantized vocabulary projection is rejected.

## Verification

The [offline tests](../tests/Switchyard.Tests/KQuantTests.cs) compare all 768 decoded floats per format with frozen results from [ggml's reference dequantizers](https://github.com/ggml-org/llama.cpp/blob/b13729/ggml/src/ggml-quants.c). They exercise expert offsets, truncation, row alignment, mixed projections, independent dot products, uneven batches and scalar execution. The tests and engine have no llama.cpp dependency.

The following runs used [Unsloth Qwen3-0.6B GGUFs](https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/tree/50968a4468ef4233ed78cd7c3de230dd1d61a56b), .NET 10 Release, four M1 Pro CPU threads, FP32 KV and the raw prompt above. We hashed the FP32 logits for all 151,936 vocabulary entries in order at each of 16 greedy steps. For each file, packed and expanded weights matched exactly with FP32 activations. Batch sizes 1 and 32 matched exactly with Q8 activations. The table shows the first 16 hexadecimal digits of each SHA-256 digest. These are same-host comparisons. CPU architecture, runtime and quantization can affect the result.

| File suffix | Packed weights, MiB | FP32 activations | Q8 activations |
| --- | ---: | --- | --- |
| Q4_K_M | 372.65 | `B99298BBDEB6CD24` | `2D7B35BACE0999B2` |
| Q5_K_M | 418.15 | `6E003D873C23A16E` | `D4E4CA1256B350AB` |
| Q6_K | 466.50 | `502A7CDC6E979B2F` | `46CA6DF42A081171` |

The [llama.cpp b13729 CPU build](https://github.com/ggml-org/llama.cpp/releases/tag/b13729) tokenized this prompt identically. Q5_K_M produced the same text over the first 12 greedy tokens. Q4_K_M diverged on token five (`1` versus `3`) and Q6_K on token three (` were` versus ` was`). Both engines placed the two candidates first and second at each divergence. Switchyard and [ggml's Q8_K activation quantizer](https://github.com/ggml-org/llama.cpp/blob/b13729/ggml/src/ggml-quants.c) use different group widths. Further work is needed to isolate the effect of activation rounding from differences in other kernels.
