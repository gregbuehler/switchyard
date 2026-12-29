# Switchyard and llama.cpp on a C# completion

The [README comparison](../../README.md#performance-vs-llamacpp) measures how fast a caller receives the **same completion**. The longer [repository session](repository-session.md) measures a different workload that includes reading files, reusing context and generating reviews.

## What matched

We ran [Switchyard 1f2b882](https://github.com/gregbuehler/switchyard/commit/1f2b882216f208d1073ed39e3fce6eb2147345a3) and [llama.cpp b13729](https://github.com/ggml-org/llama.cpp/releases/tag/b13729) on December 28, 2026. Within each pair we used the same host, [GGUF](methodology.md#reference-artifacts), 37-token input, 257-token output limit, 32-token batch limit and FP32 KV. Both CLIs used greedy sampling, a repetition penalty of 1, one sequence, no chat template, no prefix reuse and no profiling. The prompt has LF line endings and ends immediately after the last brace.

```csharp
// Implement bubble sort, insertion sort, quicksort and merge sort in C#.
public static class SortingAlgorithms
{
    public static void BubbleSort(int[] array)
    {
```

**Decode rate** is 256 divided by the seconds between the first and last generated tokens. On each host, the same parent program times both CLIs through stdout pipes. This includes sampling and output delivery. It excludes startup, loading and prompt processing.

The first token is a newline. Every measured completion ends in a non-newline character, so the reader ignores extra line breaks at exit. A read can contain several tokens. The scripts reject runs with fewer than 90% as many reads as tokens.

**Time to first and last output** starts before process launch and includes loading and prompt processing. Each observation runs in a new process with model warm-up disabled. We discard one full block of processes per series and leave the OS file cache alone. Each table cell is a separate median. These times describe a one-shot CLI invocation. A loaded server can reuse its weights.

We check **prompt and completion SHA-256 values**, output counts and timing consistency. The collectors normalize CRLF to LF and remove trailing line breaks. Both engines returned the same 1,040 bytes on Windows and the same 997 bytes in the Mac Q8 comparison. The output limit truncates the C# code. See the [graded task checks](correctness.md) for evidence about capability.

## RTX 3080 and Ryzen 7 5800X3D

Qwen3-Coder-30B-A3B-Instruct Q4_K_M ran with eight CPU workers, CUDA graphs, a 512-position GPU KV window (96 MiB) and 4,860 MiB of expert capacity. Each policy ran six times. Each engine went first in three of six blocks within each pair. With fixed placement, the observed ranges overlap. With dynamic placement, Switchyard delivered 30.3% more tokens per second. From process launch to the last token, the difference was only 0.34 s because llama.cpp produced the first token sooner.

| Policy | Decode tok/s | Range | First output | Last output |
| --- | ---: | ---: | ---: | ---: |
| Switchyard, fixed | 34.42 | 33.79–34.94 | 6.85 s | 14.29 s |
| llama.cpp, fixed | 33.99 | 33.41–34.31 | 4.96 s | 12.53 s |
| Switchyard, rolling | 56.12 | 55.82–56.27 | 6.81 s | 11.38 s |
| llama.cpp, MoE cache | 43.08 | 42.98–43.41 | 5.77 s | 11.72 s |

- With **fixed placement**, both engines hold all 128 experts in layers 0–14 on the GPU and keep the other 33 layers’ experts on the CPU. Switchyard uses contiguous placement. The llama.cpp tensor override selects the same layers. The older `-ncmoe 33` setting put the last 15 layers on the GPU.
- With **dynamic placement**, [Switchyard rolling placement](../guides/placement.md#rolling-placement-for-long-responses) starts with 1,920 slots distributed across the layers and moves experts during generation. [llama.cpp’s MoE cache](https://github.com/ggml-org/llama.cpp/blob/b13729/docs/moe-cache.md) prefills 1,919 GPU slots at startup and replaces experts on misses. The same nominal budget yielded one fewer slot in llama.cpp. Neither engine received an external routing trace.
- To tune llama.cpp we screened cache miss CPU shares of 0, 0.5 and 0.95 on a [separate iterator prompt](decode/cache-screen.jsonl). They reached 42.83, 42.70 and 40.47 tok/s respectively. We used 0 for all timed cache runs. These single 129-token trials produced different text. The first two were close, so this screen cannot establish an optimal share.

Switchyard reported 6,093.30 MiB for resident weights including experts, plus 3.27 MiB of scratch. llama.cpp reported 6,142.11 MiB of weights for the split, or 1,282.10 MiB plus a 4,860.16 MiB MoE cache. Its compute buffers were 217.58 and 18.81 MiB respectively. The expert budget and KV allocation match. Other weights and workspaces differ. These allocations exclude driver costs. We did not measure peak VRAM.

### Reproduce the GPU runs

Use the Windows x64 CUDA 13.5 distribution of llama.cpp b13729 and the matching CUDA runtime on the [test host](repository-session.md#host-and-builds). Run from the repository root in PowerShell with both executables on your path and a free GPU. Each output directory must be new.

```powershell
$settings = @{
    Model = 'models\Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf'
    Switchyard = (Get-Command switchyard.exe).Source
    Llama = (Get-Command llama-completion.exe).Source
}
.\tests\peer\Measure-Coder.ps1 @settings -Mode screen -OutDir TestResults\screen
.\tests\peer\Measure-Coder.ps1 @settings -CpuShare 0 -OutDir TestResults\windows
python tests/peer/compare_decode.py TestResults/windows
```

The [collector](../../tests/peer/Measure-Coder.ps1) records each CLI’s stdout and stderr. The [published samples](decode/windows.jsonl) use `fixed` and `rolling` for Switchyard and `split` and `cache` for llama.cpp.

## M1 Pro CPU

Qwen3-0.6B Q8_0 ran with four threads on a 16 GiB M1 Pro running macOS 26.6.2. The llama.cpp build used AppleClang 17, native optimizations and Accelerate with Metal disabled. Switchyard used packed CPU weights. Both engines evaluated 293 positions. llama.cpp reserved 512 positions and Switchyard allocated as needed. Three series each used all six process orders once after warm-up, for 18 measured processes per configuration.

| Policy | Decode tok/s | Range | First output | Last output |
| --- | ---: | ---: | ---: | ---: |
| Switchyard, Q8 activations | 88.21 | 57.26–103.92 | 0.78 s | 3.73 s |
| llama.cpp, native activations | 79.42 | 54.67–95.09 | 1.01 s | 4.29 s |
| Switchyard, FP32 activations (different completion) | 54.27 | 27.99–60.34 | 1.03 s | 5.73 s |

The Switchyard Q8 and llama.cpp completions matched. Switchyard’s default FP32 activations produced a different continuation, so we list that result separately here. The ranges overlap on this active laptop. The medians cannot predict other machines or sustained server performance.

### Reproduce the CPU runs

Use Bash or Zsh with the CPU-only `llama-completion` and Switchyard on your path. The [collector](../../tests/peer/measure_cpu.py) accepts `--switchyard` and `--llama` for explicit executable paths.

```sh
for series in 1 2 3; do
  python3 tests/peer/measure_cpu.py --model models/Qwen3-0.6B-Q8_0.gguf --out "TestResults/mac-$series"
done
python3 tests/peer/compare_decode.py TestResults/mac-{1,2,3}
```

## Verify the published samples

The [checker](../../tests/peer/compare_decode.py) reads the recorded [Windows series](decode/windows.jsonl) and [Mac series 1](decode/mac-1.jsonl), [2](decode/mac-2.jsonl) and [3](decode/mac-3.jsonl). Pass original output directories to also verify the raw completions against the digests. Round zero is excluded from every median.

```sh
python3 tests/peer/compare_decode.py docs/benchmarks/decode/windows.jsonl
python3 tests/peer/compare_decode.py docs/benchmarks/decode/mac-*.jsonl
```

The [earlier report](https://github.com/gregbuehler/switchyard/blob/1f2b882216f208d1073ed39e3fce6eb2147345a3/docs/benchmarks/llama-cpp.md), [M1 samples](llama-cpp-m1.csv) and [Windows timings](archive/cuda-decode.md) used different clocks and warm-up policies. Changes from those figures include changes in measurement.
