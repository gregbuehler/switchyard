"""Compare teacher-forced runs against one immutable capture, window by window."""
import argparse
import json
import math
import re
from pathlib import Path


def validate(report):
    if report["version"] != 1 or any(not re.fullmatch("[0-9a-f]{64}", report[field])
                                     for field in ("modelSha256", "captureSha256")):
        raise ValueError("Expected version 1 and SHA-256 identities")
    windows = report["windows"]
    if not windows or sum(w["rows"] for w in windows.values()) != report["overall"]["rows"]:
        raise ValueError("Incomplete windows")
    for row in [*windows.values(), report["overall"]]:
        if row["rows"] <= 0 or any(not math.isfinite(v) for v in row.values() if v is not None):
            raise ValueError("Invalid numerical results")
        if min(row["perplexity"], row["referencePerplexity"]) < 1 or row["meanKl"] < 0:
            raise ValueError("Invalid losses")
        for field in ("top1", "top5Overlap", "expertOverlap", "firstExpert"):
            if row[field] is not None and not 0 <= row[field] <= 1:
                raise ValueError("Invalid agreement")


def compare(base, trial, limits):
    for report in (base, trial):
        validate(report)
    if any(base[k] != trial[k] for k in ("modelSha256", "captureSha256")):
        raise ValueError("Expected the same GGUF and reference capture")
    if base["windows"].keys() != trial["windows"].keys():
        raise ValueError("Mismatched windows")

    violations = []
    deltas = {}
    for key in [*base["windows"], "overall"]:
        a, b = (r["overall"] if key == "overall" else r["windows"][key] for r in (base, trial))
        if a["rows"] != b["rows"] or a["referencePerplexity"] != b["referencePerplexity"]:
            raise ValueError("Mismatched reference scores")
        delta = {"rows": a["rows"], "perplexityRatio": b["perplexity"]/a["perplexity"]}
        for name in ("deltaNll", "meanKl", "p95Kl", "maxKl", "top1", "top5Overlap", "expertOverlap", "firstExpert"):
            if a[name] is None and b[name] is None:
                continue
            if a[name] is None or b[name] is None:
                raise ValueError("Inconsistent expert measurements")
            delta[name] = b[name] - a[name]
        deltas[key] = delta
        for metric, maximum in limits.items():
            if metric not in delta:
                raise ValueError(f"No measurements for {metric}")
            loss = -delta[metric] if metric in ("top1", "expertOverlap") else delta[metric]
            if loss > maximum:
                violations.append(dict(window=key, metric=metric, loss=loss, maximum=maximum))
    return dict(change=deltas, violations=violations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--max-nll-increase", type=float, dest="deltaNll")
    parser.add_argument("--max-kl-increase", type=float, dest="meanKl")
    parser.add_argument("--max-top1-drop", type=float, dest="top1")
    parser.add_argument("--max-expert-drop", type=float, dest="expertOverlap")
    args = vars(parser.parse_args())
    try:
        reports = [json.loads(args.pop(key).read_text()) for key in ("baseline", "candidate")]
        limits = {k: v for k, v in args.items() if v is not None}
        if any(not 0 <= n < math.inf for n in limits.values()):
            raise ValueError("Limits must be finite and nonnegative")
        result = compare(*reports, limits)
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))
    if result["violations"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
