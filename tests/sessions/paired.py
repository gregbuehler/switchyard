"""Summarize matched pairs of full 32K captures, with one fresh server per run."""

import argparse
import json
from pathlib import Path
from statistics import median

from compare import compare, load, summary


def paired(left, right):
    if not left or len(left) != len(right):
        raise ValueError("Supply the same number of captures from each engine")
    baseline = left[0]
    if len(baseline) != 8 or baseline[-1]["step"] != "32k-review":
        raise ValueError("Expected all four read and review pairs through 32K")
    for rows in left + right:
        compare(baseline, rows)
        if any(a["cached"] != b["cached"] for a, b in zip(baseline, rows)):
            raise ValueError("Different per-request prefix reuse")
        if sum(row["exact"] is True for row in rows[::2]) != 4:
            raise ValueError("Missing or failed source lookup")

    def aggregate(group):
        runs = [summary(rows) for rows in group]
        return {
            "sessions_s": [r["total_s"] for r in runs],
            "medians": {key: median(r[key] for r in runs) for key in (
                "total_s", "read_first_s", "review_post_first_tps", "review_output_tokens",
                "prompt_tokens", "cached_tokens", "checks_passed")},
        }

    return {
        "switchyard": aggregate(left),
        "llama.cpp": aggregate(right),
        "changed_answers": [compare(a, b)["changed_answers"] for a, b in zip(left, right)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--switchyard", nargs="+", type=Path, required=True)
    parser.add_argument("--llama", nargs="+", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(paired([load(p) for p in args.switchyard], [load(p) for p in args.llama]), indent=2))
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.error(str(error))
