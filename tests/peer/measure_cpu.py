"""Time C# decode on CPU from the first stdout read to the last token's bytes."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import re
import subprocess
import time

PROMPT = """// Implement bubble sort, insertion sort, quicksort and merge sort in C#.
public static class SortingAlgorithms
{
    public static void BubbleSort(int[] array)
    {"""


def measure(args, policy, block, position):
    path = args.out / f"{block}-{position}-{policy}"
    if policy == "llama":
        command = [
            args.llama, "-m", args.model, "-ngl", "0", "--offline", "--no-conversation",
            "--no-display-prompt", "--no-warmup", "--samplers", "temperature", "--temp", "0",
            "--repeat-penalty", "1", "-n", "257", "-p", PROMPT, "-t", "4", "-tb", "4",
            "-c", "512", "-b", "32", "-ub", "32", "-ctk", "f32", "-ctv", "f32",
        ]
    else:
        command = [
            args.switchyard, "run", args.model, PROMPT, "--temperature", "0", "--repeat-penalty", "1",
            "--max-tokens", "257", "--threads", "4", "--batch-size", "32", "--activations", policy,
            "--kv-cache", "f32", "--stats",
        ]

    chunks = []
    with path.with_suffix(".log").open("wb") as log:
        start = time.perf_counter()
        with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=log, bufsize=0) as proc:
            while chunk := proc.stdout.read(4096):
                chunks.append(((time.perf_counter() - start) * 1000, chunk))
        if proc.returncode:
            raise ValueError(f"CLI failed, see {path}.log")

    raw = b"".join(chunk for _, chunk in chunks)
    path.with_suffix(".out").write_bytes(raw)
    diagnostics = path.with_suffix(".log").read_text(encoding="utf-8")
    if policy == "llama":
        if not (re.search(r"prompt eval time = .*?/\s+37 tokens", diagnostics)
                and re.search(r"eval time = .*?/\s+256 runs", diagnostics)):
            raise ValueError(f"Unexpected llama.cpp token count in {path}.log")
    elif not re.search(r"^257 tokens ", diagnostics, re.M):
        raise ValueError(f"Unexpected Switchyard token count in {path}.log")
    if len(chunks) < 257 * 0.9:
        raise ValueError(f"Buffered output in {path}.out")
    first = chunks[0][0]
    last = next(t for t, chunk in reversed(chunks) if chunk.rstrip(b"\r\n"))
    answer = raw.replace(b"\r\n", b"\n").rstrip(b"\n")
    return dict(round=block, position=position, policy=policy,
                prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest(),
                tokens=257, chunks=len(chunks), answer_sha256=hashlib.sha256(answer).hexdigest(),
                first_ms=round(first, 3), last_ms=round(last, 3),
                decode_tps=round(256000 / (last - first), 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--switchyard", default="switchyard")
    parser.add_argument("--llama", default="llama-completion")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    policies = ("f32", "llama", "q8")
    # One warm-up block followed by every ordering once.
    with (args.out / "runs.jsonl").open("w", encoding="utf-8") as log:
        for block, order in enumerate([policies, *itertools.permutations(policies)]):
            for position, policy in enumerate(order, 1):
                row = measure(args, policy, block, position)
                print(json.dumps(row), file=log, flush=True)
                print(block, policy, row["decode_tps"], flush=True)


if __name__ == "__main__":
    main()
