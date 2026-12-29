"""Check matched C# completions and summarize independent CLI measurements."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import statistics

from measure_cpu import PROMPT


def load(path):
    log = path / "runs.jsonl" if path.is_dir() else path
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    if path.is_dir():
        for row in rows:
            output = path / f"{row['round']}-{row['position']}-{row['policy']}.out"
            text = output.read_bytes().replace(b"\r\n", b"\n").rstrip(b"\n")
            if hashlib.sha256(text).hexdigest() != row["answer_sha256"]:
                raise ValueError(f"Completion digest mismatch in {output}")
    return rows


def check_series(rows):
    policies = {row["policy"] for row in rows}
    if policies == {"fixed", "split", "rolling", "cache"}:
        if len({row["cpu_share"] for row in rows if row["policy"] == "cache"}) != 1:
            raise ValueError("CPU share changed between runs")
        matched = policies
    elif policies == {"llama", "q8", "f32"}:
        matched = {"llama", "q8"}
    else:
        raise ValueError("Expected the complete set of Windows or Mac policies")

    expected = hashlib.sha256(PROMPT.encode()).hexdigest()
    if any(row["prompt_sha256"] != expected for row in rows):
        raise ValueError("Unexpected prompt")
    outputs = {row["answer_sha256"] for row in rows if row["policy"] in matched}
    if len(outputs) != 1:
        raise ValueError("Different output text in matched comparison")

    blocks = defaultdict(list)
    for row in rows:
        if row["tokens"] != 257 or row["chunks"] < 0.9 * 257:
            raise ValueError("Unexpected output count or buffering")
        elapsed = row["last_ms"] - row["first_ms"]
        if not (0 < row["first_ms"] < row["last_ms"] < math.inf
                and math.isclose(256000 / elapsed, row["decode_tps"], abs_tol=0.0001)):
            raise ValueError("Invalid timing or decode rate")
        blocks[row["round"]].append(row)
    if sorted(blocks) != list(range(7)):
        raise ValueError("Expected one warm-up block and six timed blocks")
    for block in blocks.values():
        if ({r["policy"] for r in block} != policies or
                sorted(r["position"] for r in block) != list(range(1, len(policies) + 1))):
            raise ValueError("Incomplete or duplicate block")

    return policies, outputs.pop()


def summarize(*series):
    policies, digest = check_series(series[0])
    for runs in series[1:]:
        if check_series(runs) != (policies, digest):
            raise ValueError("Policies or matched completion changed across series")
    rows = [row for runs in series for row in runs]
    result = {}
    for policy in sorted(policies):
        timed = [r for r in rows if r["round"] and r["policy"] == policy]
        rates = [r["decode_tps"] for r in timed]
        result[policy] = dict(samples=len(timed), median_tps=statistics.median(rates),
                              min_tps=min(rates), max_tps=max(rates),
                              first_ms=statistics.median(r["first_ms"] for r in timed),
                              last_ms=statistics.median(r["last_ms"] for r in timed))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="JSONL files or original directories with .out files")
    args = parser.parse_args()
    try:
        print(json.dumps(summarize(*(load(path) for path in args.runs)), indent=2))
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
