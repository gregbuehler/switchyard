"""Compare latency only when matched longform requests produce identical answers."""

import argparse
import json
import math
from pathlib import Path

from fixtures import ORIGINAL
from score import assess


def load(folders):
    result = {}
    for folder in folders:
        with (folder / "runs.jsonl").open(encoding="utf-8") as records:
            for line in records:
                row = assess(folder, json.loads(line), replay=None)
                key = (row["task"], row["target"], row.get("variant", ORIGINAL), row["run"])
                if key in result:
                    raise ValueError(f"Duplicate capture for {key}")
                result[key] = row
    if not result:
        raise ValueError("Empty capture")
    return result


def complete(row):
    # A wrong answer is still useful for timing if it is reproduced exactly.
    return (
        "error" not in row
        and "finished" not in row["failed"]
        and "input within 10%" not in row["failed"]
        and not row["cached_tokens"]
        and not row["reasoning_tokens"]
        and 0 < row["generated_tokens"] <= row["limit"]
        and row["first_visible_s"] is not None
        and math.isfinite(row["total_s"])
        and 0 < row["first_visible_s"] <= row["total_s"]
    )


def compare(baseline, candidate, *, allow_subset=False):
    missing = baseline.keys() - candidate.keys()
    if missing and not allow_subset:
        raise ValueError(
            f"Missing {len(missing)} candidate captures. Use --allow-subset for a partial comparison."
        )
    pairs = []
    for key, after in candidate.items():
        before = baseline.get(key)
        if before is None:
            raise ValueError(f"No baseline for {key}")
        for field in ("sha256", "limit", "model"):
            if before[field] != after[field]:
                raise ValueError(f"Different {field} for {key}")
        valid = complete(before) and complete(after)
        same = valid and all(
            before[k] == after[k] for k in ("answer_sha256", "prompt_tokens", "generated_tokens")
        )
        item = dict(zip(("task", "target", "variant", "run"), key))
        item.update(baseline=before["engine"], candidate=after["engine"], matched=same)
        if not same:
            item["reason"] = "changed answer or token count" if valid else "ineligible capture"
        for field in ("first_visible_s", "total_s"):
            item[field] = [before.get(field), after.get(field)]
            item[field + "_speedup"] = before[field] / after[field] if same else None
        pairs.append(item)
    return {"unused_baselines": [list(k) for k in baseline if k in missing], "pairs": pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path, nargs="+")
    parser.add_argument("--allow-subset", action="store_true", help="Allow and list unused baseline cases.")
    args = parser.parse_args()
    try:
        report = compare(load([args.baseline]), load(args.candidate), allow_subset=args.allow_subset)
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))
    if not all(p["matched"] for p in report["pairs"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
