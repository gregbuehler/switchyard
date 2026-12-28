# Roadmap

The [runtime](architecture/runtime.md), [CLI](guides/cli.md) and [HTTP reference](guides/http-api.md) describe the current implementation. These are open engineering questions.

## Release checks

- Run the [contributor checks](../CONTRIBUTING.md) on a clean checkout without model downloads. Run optional integrations on the hardware listed in the release notes.
- Review licensing, third-party notices, fixtures and redistribution terms for packaged artifacts.
- Check tracked files and Git history for secrets, personal data, local paths and large files. Review the visibility of issue discussions and build logs separately.
- Confirm the [support table](../README.md#compatibility), command examples and HTTP behavior match the release build.

## Model coverage

- Extend the [Granite reference](architecture/granite.md) to longer prompts, multiple templates and accelerated paths.
- Compare constrained tool argument generation with [strict validation](guides/coder-tools.md). Measure correct actions and recovery across multi-file Pi tasks.
- Add a reasoning-capable MoE comparison. Test multiple output budgets and seeds on held-out workflows.

## Execution and deployment

- Evaluate batched GPU prefill and tiled device attention with the [long-context checks](guides/long-context.md). Compare end-to-end time and peak memory at 2K to 32K positions.
- Extend [local tuning](guides/tuning.md) to search CUDA allocation and placement within a user-specified budget.
- Repeat the Windows CUDA checks with a Linux NVIDIA device. Compare long prefixes, session switches and partial residency against CPU reference runs.
- Measure both latency and peak memory before choosing defaults for KV placement, cache size and expert residency. Compare calibration traces on disjoint prompts.
- Evaluate other compute backends against the [same execution checks](benchmarks/methodology.md#execution-checks). Decide on network deployment separately from the loopback API.

## Optional inference experiments

- Test greedy self-speculation and resident-expert drafts against the full target. Record accepted tokens per round and verification cost. Keep approximate routing and layer experiments explicit.
- Extend the [numerical checks](benchmarks/methodology.md#numerical-checks) with longer, forced prefixes. Publish task-level regressions alongside throughput. Validate on fresh tasks before changing defaults.

The [engine survey](research/moe-survey.md) and [inference experiments](research/inference-options.md) collect candidate techniques and references.
