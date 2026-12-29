"""Compare captured sessions with the same request sequence, including prefix reuse."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path


def load(path):
    rows = []
    log = path / "runs.jsonl" if path.is_dir() else path
    for line in log.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if not re.fullmatch(r"(4|8|16|32|64)k-(read|review)", row["step"]):
            raise ValueError("Unknown session step")
        if path.is_dir():
            answer = (path / (row["step"] + ".txt")).read_bytes().decode("utf-8")
        else:
            answer = row["answer"]
        digest = hashlib.sha256(answer.encode("utf-8")).hexdigest()
        if row.get("answer_sha256", digest) != digest:
            raise ValueError(f"{row['step']}: changed answer")
        row["answer_sha256"] = digest
        if row["expected"] is not None:
            row["exact"] = answer.strip() == row["expected"]
        rows.append(row)
    return rows


def summary(rows):
    reads = [r for r in rows if r["step"].endswith("-read")]
    reviews = [r for r in rows if r["step"].endswith("-review")]
    seconds = sum(r["total_s"] - r["first_s"] for r in reviews)
    tokens = sum(r["output"] - 1 for r in reviews)
    return {
        "engine": rows[0]["engine"],
        "total_s": sum(r["total_s"] for r in rows),
        "read_first_s": sum(r["first_s"] for r in reads),
        "review_first_s": sum(r["first_s"] for r in reviews),
        "review_output_tokens": sum(r["output"] for r in reviews),
        "review_post_first_tps": tokens / seconds if seconds > 0 else None,
        "prompt_tokens": sum(r["prompt"] for r in rows),
        "cached_tokens": sum(r["cached"] for r in rows),
        "checks_passed": sum(r["exact"] is True for r in reads),
        "checks_total": len(reads),
    }


def compare(left, right, *, prefix=False):
    if prefix:
        left = left[:len(right)]
    steps = [r["step"] for r in left]
    if not steps or len(set(steps)) != len(steps) or steps != [r["step"] for r in right]:
        raise ValueError("Expected the same nonempty sequence of unique requests")
    if len(steps) % 2 or any(not r.endswith("-read") or s != r[:-4] + "review"
                             for r, s in zip(steps[::2], steps[1::2])):
        raise ValueError("Each read needs its review")
    changed = []
    for a, b in zip(left, right):
        for key in ("request_sha256", "prompt", "expected"):
            if a[key] != b[key]:
                raise ValueError(f"{a['step']}: different {key}")
        for r in (a, b):
            if r["finish"] != "stop" or r["output"] <= 0 or not 0 < r["first_s"] <= r["total_s"] < math.inf:
                raise ValueError(f"{r['step']}: incomplete response or invalid time")
            if not isinstance(r["cached"], int) or not 0 <= r["cached"] <= r["prompt"]:
                raise ValueError(f"{r['step']}: invalid or missing prefix usage")
        if a["answer_sha256"] != b["answer_sha256"] or a["output"] != b["output"]:
            changed.append(a["step"])
    return {"runs": [summary(left), summary(right)], "changed_answers": changed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--prefix", action="store_true", help="Compare a shorter replay starting at the same first read")
    parser.add_argument("--require-identical", action="store_true", help="Fail on different output bytes or token counts")
    args = parser.parse_args()
    try:
        report = compare(load(args.baseline), load(args.candidate), prefix=args.prefix)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))
    if any(r["checks_passed"] != r["checks_total"] for r in report["runs"]):
        raise SystemExit("A source lookup failed")
    if args.require_identical and report["changed_answers"]:
        raise SystemExit("Changed answers")


if __name__ == "__main__":
    main()
