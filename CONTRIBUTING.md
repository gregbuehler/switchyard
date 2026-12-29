# Working on Switchyard

Use the [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0). Run these checks from the repository root.

```sh
dotnet build -c Release -warnaserror
dotnet test -c Release --no-build
dotnet format --verify-no-changes --no-restore
python3 tests/check_docs.py
python3 tests/longform/test_longform.py
python3 tests/sessions/test_sessions.py
python3 tests/fidelity/test_fidelity.py
python3 tests/capability/test_capability.py
```

The main test suite uses generated GGUF fixtures and needs no model downloads. The first build restores NuGet dependencies. Tests requiring real models or device access skip when their prerequisites are absent. The documentation and offline benchmark checks use the Python 3.9+ standard library.

[CI](.github/workflows/ci.yml) builds and tests on Linux x64, macOS arm64 and Windows x64. It also tests an unpacked self-contained executable on each platform. See the [release guide](docs/releasing.md) to reproduce that check locally.

## Optional integration checks

- Follow the [fixture examples](docs/guides/examples.md) to add TinyStories or Qwen3-0.6B under `models/`. Run `python3 tests/smoke.py` after a Release build with TinyStories present. This starts a temporary loopback service.
- Run the [Granite CPU peer test](docs/architecture/granite.md#regression-checks) with `SWITCHYARD_GRANITE_GGUF` or the pinned file under `models/`.
- Run `python3 tests/pi_coder.py` against a local [Coder service](docs/guides/coder-tools.md#pi-cli-check) for a real Pi read, edit and verification loop.
- For [long-context generation](docs/benchmarks/longform.md), capture model output in `TestResults/`. The offline tests include both reference artifacts. Set `SWITCHYARD_WASI` to include poker replay tests.
- On Apple silicon use `dotnet test -c Release -p:EnableMetal=true` to include the native projection bridge.
- For [CUDA checks](docs/guides/cuda.md#build-and-verification) set `SWITCHYARD_TEST_CUDA=1` on a suitable host. For the [full-model peer test](docs/benchmarks/correctness.md#independent-numerical-check), point `SWITCHYARD_CODER_GGUF` at the pinned Q4_K_M file.

## Scope a change

The [runtime overview](docs/architecture/runtime.md) maps the source tree. For model support, follow the [architecture guide](docs/architecture/adding-models.md). Include a small offline regression case with changes to loading, scheduling, sampling or protocol behavior.

For performance work, describe the hardware and build, exact model, prompt length, cache state, sampling policy and measurement boundaries. Compare against a named revision. Include [correctness evidence](docs/benchmarks/README.md) and any untested backends. Keep experimental behavior opt-in.

Use synthetic or redistributable inputs. Leave model files, local paths, credentials, personal conversations and generated build products out of commits. Include the reproduction commands and note any remaining limitations.

Switchyard uses the [MIT license](LICENSE). Preserve the original license and attribution of any third-party material.
