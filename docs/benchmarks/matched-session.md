# A matched 32K repository session

We replayed the [same eight requests](repository-session.md#how-to-rerun) on [Switchyard 1f2b882](https://github.com/gregbuehler/switchyard/commit/1f2b882216f208d1073ed39e3fce6eb2147345a3) and [llama.cpp b13729](https://github.com/ggml-org/llama.cpp/releases/tag/b13729) on December 28, 2026. The session grows through 4K, 8K, 16K and 32K. Each stage asks for a fact from source code and then a short review. A fixed transcript gives both servers the same next request even when their reviews differ.

**Median session time was 8.32 s shorter with llama.cpp.** Across the four reads, its median wait for first text was 6.53 s shorter. The fixed transcript keeps the read workload the same even when one engine writes longer reviews.

| Median of five fresh sessions | Switchyard | llama.cpp |
| --- | ---: | ---: |
| Full session | 49.78 s | 41.46 s |
| Read wait | 33.78 s | 27.25 s |
| Generated review tokens | 350 | 361 |
| Review tokens/s after first text | 27.70 | 30.88 |
| Correct source lookups | 4/4 | 4/4 |

**Read wait** sums client time to first text on the four file reads. Those reads add 31,972 uncached positions. The reviews add another 212. **Session time** sums the durations of all eight HTTP streams through the final marker. It includes tokenization, prefill, caching and generation. It excludes startup, model load and gaps between requests. Each statistic is computed per session before taking the median.

Both engines **passed every lookup**. Their 8K reviews matched. The 4K, 16K and 32K reviews differed in all five pairs. The four exact lookups are the only graded answers. The free-form reviews include mistakes. For example, at 16K the first Switchyard review expects three shared positions for `ABD` and `ABE`, which share two characters. The first llama.cpp review expects two cached tokens from a four-character prefix without establishing its tokenization. The [capability tests](fidelity.md) measure answer quality separately.

## Controls

- We used the same [Qwen3-Coder-30B-A3B-Instruct Q4_K_M file](methodology.md#reference-artifacts), Ryzen 7 5800X3D, RTX 3080, eight CPU workers and one active request. The Windows x64 servers ran one at a time. A Mac client used a single SSH connection with loopback forwarding.
- Both engines kept the experts for layers 0–9 on the GPU, 1,280 experts totaling 3,240 MiB. Experts for layers 10–47 stayed on the host between batches. Neither engine moved experts into permanent slots during decode. Both engines could upload additional experts to process large prompts.
- Both used a 34,816-position FP16 GPU KV window (3,264 MiB), a 2,048-position limit on large GPU prompt batches and greedy decoding. Switchyard used Q8 activations with a 128-position ordinary batch limit. llama.cpp used native arithmetic. The engines can split work differently within those limits.
- Switchyard reported 4,473.30 MiB of resident weights and 372.24 MiB of scratch. llama.cpp reported 4,522.10 MiB and 563.18 MiB respectively. The same experts and KV fit on both. Other weights, workspaces and driver allocations differ.
- Every trial started with a new server and empty prompt cache. We alternated which engine went first in each pair. The [checker](../../tests/sessions/paired.py) verifies request hashes, prompt token counts, per-turn cache reuse, stop conditions and lookup results across all ten captures. Each session reused 90,739 of 122,923 input positions.

### Sessions in execution order

| Pair | First engine | Switchyard | llama.cpp |
| --- | --- | ---: | ---: |
| 1 | Switchyard | [52.85 s](sessions/fixed-2048/switchyard-1.jsonl) | [41.45 s](sessions/fixed-2048/llama-1.jsonl) |
| 2 | llama.cpp | [50.37 s](sessions/fixed-2048/switchyard-2.jsonl) | [41.36 s](sessions/fixed-2048/llama-2.jsonl) |
| 3 | Switchyard | [49.44 s](sessions/fixed-2048/switchyard-3.jsonl) | [41.46 s](sessions/fixed-2048/llama-3.jsonl) |
| 4 | llama.cpp | [49.55 s](sessions/fixed-2048/switchyard-4.jsonl) | [41.57 s](sessions/fixed-2048/llama-4.jsonl) |
| 5 | Switchyard | [49.78 s](sessions/fixed-2048/switchyard-5.jsonl) | [41.48 s](sessions/fixed-2048/llama-5.jsonl) |

The [earlier 31.61 s Switchyard median](repository-session.md#streamed-moe-prefill) used 8,192-token prefill, rolling placement and a different build. The [peer batch sweep](llama-offload.md#full-32k-session) found llama.cpp’s best observed time at 2,048. Those experiments answer a tuning question. This comparison holds the prefill limit and resident expert layers fixed.

## Reproduce

Run the following commands separately from a shell on the [Windows test host](repository-session.md#host-and-builds). Set `model` to the same local GGUF for each. The examples use Bash quoting. Assign each fresh server a loopback port and forward it to the client.

```sh
switchyard serve "$model" --model-id bench --port "$port" --threads 8 \
  --activations q8 --kv-cache f16 --batch-size 128 --prompt-cache 65536 \
  --cache-continuations --cuda-graphs --cuda-flash --cuda-placement contiguous \
  --cuda-kv 34816 --cuda-mib 7738 --cuda-moe-prefill 2048 --monitor

llama-server -m "$model" --offline --host 127.0.0.1 --port "$port" --alias bench \
  -np 1 -t 8 -tb 8 -c 34816 -ctk f16 -ctv f16 -fa on --fit off -ngl 99 \
  -ot 'blk\.([1-3][0-9]|4[0-7])\.ffn_(up|down|gate|gate_up)_exps=CPU' \
  --cache-ram 6144 --load-mode none -lv 4 -b 2048 -ub 2048 \
  --samplers temperature --repeat-penalty 1
```

From a checkout containing the [pinned source revision](repository-session.md#how-to-rerun), set `port` to the forwarded client port and `label` to a fresh name, such as `switchyard-1`. Capture each session once. Stop the server after each capture.

```sh
python3 tests/sessions/run.py --engine "$label" --port "$port" --out "TestResults/$label" --max-k 32
```

Check the published data with the command below. To check your own captures, pass the run directories in matching pair order instead of the JSONL files.

```sh
dir=docs/benchmarks/sessions/fixed-2048
python3 tests/sessions/paired.py --switchyard "$dir"/switchyard-*.jsonl --llama "$dir"/llama-*.jsonl
```
