"""Recheck all truncations at a larger budget without altering the original score."""
import argparse
import json
from pathlib import Path

from cases import cases
from compare import load, summary
from run import attempt, submit


def select(rows, limit):
    tasks = list(cases(rows[0]["split"]))
    if [r["key"] for r in rows] != [task.key for task in tasks]:
        raise ValueError("Expected a complete original partition")
    if limit <= rows[0]["limit"]:
        raise ValueError("Use a higher token limit than the original run")
    return [task for row, task in zip(rows, tasks) if row["failure"] == "truncated"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("--port", type=int, default=19147)
    parser.add_argument("--max-tokens", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    original = load(args.original)
    tasks = select(original, args.max_tokens)
    if not tasks:
        parser.error("No truncations in original run")
    model, engine = original[0]["model"], original[0]["engine"]
    results = []
    with args.out.open("x", encoding="utf-8") as out:
        for task in tasks:
            row = attempt(task, model, args.max_tokens, lambda payload: submit(args.port, payload))
            row.update(engine=engine, model=model)
            results.append(row)
            print(json.dumps(row), file=out, flush=True)
    print(json.dumps(dict(original_limit=original[0]["limit"], diagnostic_limit=args.max_tokens,
                          rechecked=summary(results)), indent=2))


if __name__ == "__main__":
    main()
