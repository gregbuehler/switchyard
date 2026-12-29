"""Compare paired capability checks. Time includes all attempts and follow-ups."""
import argparse
import collections
import json
import math
import random
from pathlib import Path

from cases import cases
from run import fingerprint


def load(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows or len({r["key"] for r in rows}) != len(rows):
        raise ValueError("Expected nonempty unique task IDs")
    if len({(r["engine"], r["model"], r["split"], r["limit"]) for r in rows}) != 1:
        raise ValueError("Mixed experiment settings")
    tasks = {task.key: task for task in cases(rows[0]["split"])}
    for r in rows:
        task = tasks.get(r["key"])
        if (task is None or task.family != r["family"] or task.category != r["category"]
                or r["limit"] < 1 or r["fingerprint"] != fingerprint(task, r["limit"])):
            raise ValueError("Tasks, schemas or limits differ from the frozen suite")
        if not r["turns"] or any(not 0 < t["seconds"] < math.inf for t in r["turns"]):
            raise ValueError("Invalid timings")
        if r["failure"] is None:
            finishes = [t["finish"] for t in r["turns"]]
            expected = ["tool_calls", "stop"] if task.category == "tool" else ["stop"] * (2 if task.followup else 1)
            if finishes != expected:
                raise ValueError("Incomplete success")
    return rows


def summary(rows):
    successes = sum(r["failure"] is None for r in rows)
    turns = [t for r in rows for t in r["turns"]]
    seconds = sum(t["seconds"] for t in turns)
    missing = sum("output" not in t for t in turns)
    output = None if missing else sum(t["output"] for t in turns)
    return dict(engine=rows[0]["engine"], passed=successes, total=len(rows), requests=len(turns),
                missing_usage=missing, output_tokens=output,
                output_per_success=round(output/successes, 3) if successes and not missing else None,
                seconds=round(seconds, 3), seconds_per_success=round(seconds/successes, 3) if successes else None,
                failures=dict(collections.Counter(r["failure"] for r in rows if r["failure"])))


def paired(a, b):
    if [(r["key"], r["fingerprint"]) for r in a] != [(r["key"], r["fingerprint"]) for r in b]:
        raise ValueError("Expected identical tasks, order, schemas and limits")
    losses, gains, different_lengths, missing_lengths = [], [], [], []
    families = collections.defaultdict(list)
    for old, new in zip(a, b):
        # The initial request is fixed. Later turns may include different model answers.
        left, right = (row["turns"][0].get("prompt") for row in (old, new))
        if left is None or right is None:
            missing_lengths.append(old["key"])
        elif left != right:
            different_lengths.append(old["key"])
        change = int(new["failure"] is None) - int(old["failure"] is None)
        if change:
            (gains if change > 0 else losses).append(old["key"])
        families[old["category"], old["family"]].append(change)
    # Resample whole template families to keep related instances together.
    # A descriptive interval only. One family cannot estimate between-family variance.
    groups = [(sum(v), len(v)) for v in families.values()]
    interval = None
    if len(groups) >= 2:
        rng = random.Random(271)
        samples = []
        for _ in range(4000):
            sample = rng.choices(groups, k=len(groups))
            samples.append(sum(v for v, _ in sample)/sum(n for _, n in sample))
        samples.sort()
        interval = [round(samples[i], 4) for i in (100, 3899)]
    return dict(runs=[summary(a), summary(b)], gained=gains, lost=losses, families=len(groups),
                first_prompt_counts_differ=different_lengths, first_prompt_counts_missing=missing_lengths,
                delta=round((len(gains)-len(losses))/len(a), 4), family_bootstrap_95=interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--sample", action="store_true", help="Allow an incomplete development smoke comparison")
    parser.add_argument("--max-losses", type=int, help="Fail if more previously successful cases regress, even if others improve")
    args = parser.parse_args()
    if args.max_losses is not None and (args.max_losses < 0 or args.sample):
        parser.error("Use --max-losses with a complete partition and a nonnegative limit")
    a, b = load(args.reference), load(args.candidate)
    split = a[0]["split"]
    if [r["key"] for r in a] != [t.key for t in cases(split)] and not (args.sample and split == "dev"):
        parser.error("Incomplete partition")
    result = paired(a, b)
    result["categories"] = {key: paired([x for x in a if x["category"] == key],
                                        [x for x in b if x["category"] == key])
                            for key in sorted({x["category"] for x in a})}
    print(json.dumps(result, indent=2))
    if args.max_losses is not None and len(result["lost"]) > args.max_losses:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
