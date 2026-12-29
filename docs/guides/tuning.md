# Tune a model for this machine

`switchyard tune` runs local inference with several CPU worker counts, prompt batch sizes and activation precisions. It ranks candidates by median elapsed time for a complete greedy request. The model loads once. Existing commands keep their defaults until you add `--tuned`.

```sh
switchyard tune model.gguf
switchyard plan model.gguf --tuned
switchyard run model.gguf "The answer to 3 + 4 is" --tuned
switchyard serve model.gguf --tuned
```

Use a representative raw prompt and output length. The default is a short arithmetic prompt with up to 16 generated tokens and three timed runs per trial. Tune on an otherwise idle host using the same build and power settings you use for inference. To optimize longer responses, increase the limit and choose a prompt likely to keep generating.

```sh
switchyard tune model.gguf "Write a function that merges two sorted lists." --max-tokens 96 --runs 5
switchyard bench model.gguf --tasks tests/qwen-tasks.json --effort none --report baseline.json
switchyard bench model.gguf --tasks tests/qwen-tasks.json --effort none --tuned --report tuned.json
switchyard compare baseline.json tuned.json
```

Check task success, time per successful answer and first-answer latency on fresh cases. A short greedy probe is a check for obvious regressions. It cannot establish answer quality on other prompts, long contexts or sampled conversations.

## Precision and timing

The reference uses the normal CPU kernel, packed weights, FP32 activations, FP32 KV and the requested device settings. Each candidate gets one warm-up and `--runs` timed, uncached requests. Timing starts before tokenization and session allocation. The first-token time includes prefill and the initial output projection. Total time ends after the final sample. Model loading, fingerprinting and printing are outside both measurements.

Switchyard tries the default worker count, 1, 2, 8, half of the visible logical processors and the full count, removing duplicates and unsupported counts. CPU trials start at batch 32. For the fastest matching thread count in each precision, prompts longer than eight tokens also try batch 8. Prompts longer than 32 tokens add batch 64, and those longer than 64 add batch 128. Larger batches can reuse weights across more prompt tokens routed to the same expert. They also need more temporary memory. CUDA trials keep batch 32 because changing it can change device residency.

The warm-up and every timed run must reproduce the complete reference token ID sequence, including its length. A faster trial with different tokens is excluded. `--tuned` selects the fastest eligible FP32 trial. If packed projections and the loaded weight layout allow it, the tuner also measures approximate Q8 activation rounding. Reuse requires a separate opt-in.

```sh
switchyard run model.gguf "The answer to 3 + 4 is" --tuned --activations q8
```

This fails when no measured Q8 trial matched the reference. An explicit `--activations q8` without `--tuned` remains available for manual testing. Q8 activations and [KV precision](cli.md) are independent. The tuner always uses FP32 KV.

## Tune with a fixed CUDA budget

On a supported [CUDA host](cuda.md), supply the same weight cap, device ordinal, placement and graph setting to both commands. The example budget is illustrative.

```sh
switchyard tune model.gguf --cuda-mib 4096 --cuda-graphs
switchyard serve model.gguf --cuda-mib 4096 --cuda-graphs --tuned
```

CUDA trials optimize worker count and activation precision while retaining the original device allocation. Batch size stays at 32 because it affects workspace and residency. The default round-robin and MoE contiguous placements have fixed ordering. Other placement policies and device KV need separate experiments. With `--cuda-graphs`, each activation precision has its own captured projections.

When loading weights, Switchyard checks the GPU model name, resident weight bytes, workspace size and counts of resident projections and experts before uploading weights. A change in available VRAM can change the allocation even with the same cap. If the allocation differs, restore the available memory or rerun `tune`. Identical GPU models at the same ordinal can share a profile when their allocations match. `plan --tuned` remains an offline preview and cannot verify the live GPU.

## Saved profiles

Profiles live in `~/.switchyard/tuning/`. The key includes the Switchyard module build ID, a SHA-256 digest of the full GGUF, CPU model, visible processor count, platform, .NET runtime, kernel features and requested CUDA settings. A build with changed engine code or embedded CUDA kernels gets its own profile. Each explicit reuse reads the GGUF for the digest, including `plan --tuned`. Budget this extra read for large models. A renamed identical file can reuse its profile. Replacing weights under the same name requires another tuning run.

The JSON contains identity, CUDA residency when applicable, token counts, measured timings and match flags. It omits prompt text, generated text, token IDs and model paths. A successful rerun atomically replaces the matching file. A missing, incompatible or invalid profile fails explicitly. Retune after changes to the driver, workload or power configuration because those changes are outside the profile key.

Use `--tuned` on local `run`, `serve`, `plan` or `bench`. For a remote client, tune on the host and start the server with the flag. Manual CPU or KV overrides other than `--activations`, dynamic expert maps, layer changes, drafts and Metal output require separate runs. A standalone [packed model](mixed-precision.md) has its own profile.
