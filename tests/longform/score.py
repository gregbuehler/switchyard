"""Audit saved artifacts without asking a model to judge its own answers."""

import argparse
import ast
import json
import re
from hashlib import sha256
from pathlib import Path
from statistics import median

from fixtures import CONTROL, ORIGINAL, REVISION, messages
from replay import check
from rubric import deck_grade, poker_grade
from run import encode


def poker(text, replay=None):
    block = re.fullmatch(r"\s*```python[ \t]*\n(.*?)\n```\s*", text, re.DOTALL)
    program = block.group(1) if block else ""
    try:
        tree = ast.parse(program)
        doc = ast.get_docstring(tree) or ""
        executable = any(
            not isinstance(node, (ast.Expr, ast.Import, ast.ImportFrom))
            or (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call))
            for node in tree.body
        )
    except (ValueError, SyntaxError, RecursionError):
        doc, executable = "", False
    checks = {
        "single python block": bool(block) and "```" not in program,
        "nonempty Python syntax": executable,
        "module docstring": bool(doc.strip()),
        "QA receipts": sorted(re.findall(r"^\s*CHECK\s+(.+?)\s*$", doc, re.MULTILINE))
        == ["A straight 33", "B full_house 42", "C straight_flush 74"],
    }
    probes = {}
    if replay:
        strict, probes = check(replay, program if executable else "")
        checks.update(strict)
    details = {"replayed": bool(replay and executable), "grade": poker_grade(checks, doc, probes)}
    if executable and "alternate_inputs" in probes:
        details["alternate_inputs"] = probes["alternate_inputs"]
    return checks, details


def words(text):
    return len(re.findall(r"\b[\w]+(?:[’'-][\w]+)*\b", re.sub(r"\[(?:UNICEF|UNDP)\]", "", text)))


def deck(text, review=None):
    pages = re.split(r"^##[ \t]+", text, flags=re.MULTILINE)
    checks = {"five slides": not pages[0].strip() and len(pages) == 6}
    slides = pages[1:]
    durations, lengths = [], []
    bullet_layout = note_layout = bool(slides)
    for slide in slides:
        title, _, body = slide.partition("\n")
        stamp = re.fullmatch(r".+\[(\d{1,3})s\]\s*", title)
        durations.append(int(stamp[1]) if stamp else 0)
        # Count spoken words separately from enforcing the requested heading format.
        fields = re.split(
            r"^[ \t]*(?:[-*] )?[*_]{0,2}(?:Speaker )?Notes[*_]{0,2}:[*_]{0,2}[ \t]*",
            body,
            flags=re.MULTILINE | re.IGNORECASE,
        )
        bullets = [line.strip() for line in fields[0].splitlines() if line.strip()]
        note_layout &= len(fields) == 2 and bool(re.search(r"^Notes:", body, re.MULTILINE))
        bullet_layout &= 2 <= len(bullets) <= 3 and all(
            line.startswith("- ") and 1 <= words(line) <= 16 for line in bullets
        )
        lengths.append(sum(words(part) for part in fields[1:]))
    opening, closing = (slides[0], slides[-1]) if slides else ("", "")

    def has(content, *patterns):
        return all(re.search(pattern, content, re.IGNORECASE) is not None for pattern in patterns)

    checks.update(
        {
            "bullets and notes": checks["five slides"] and bullet_layout and note_layout,
            "300 seconds": sum(durations) == 300 and min(durations) > 0,
            "spoken length": 550 <= sum(lengths) <= 650,
            "pace per slide": bool(slides)
            and all(s and 90 * s <= 60 * n <= 155 * s for s, n in zip(durations, lengths)),
            "topic and framing": has(
                text, "Boko Haram", "countering violent extremism", r"fictional|simulated|hypothetical"
            ),
            "mandate": has(opening, "Open Doors", r"\b90[ -]day") and has(text, "local education council"),
            "source labels": "[UNICEF]" in text and "[UNDP]" in text,
            "budget lines": has(text, r"\b18,?000\b", r"\b9,?000\b", r"\b3,?000\b"),
            "decision and review": has(
                closing,
                r"\b30,?000\b",
                r"\bday[ -]60\b|\b60[ -]day",
                r"approv|authori[sz]|request|endorse|allocat",
            ),
            "protections": has(
                text,
                "informed consent",
                "confidential",
                "anonymous",
                "aggregate",
                r"pause|suspend|halt",
                "breach",
            ),
            "access measures": has(text, "attendance", "referral", "recruitment"),
        }
    )
    return checks, {
        "grade": deck_grade(checks, text, bullet_layout, note_layout and all(lengths), review),
        "slides": len(slides),
        "seconds": sum(durations),
        "spoken_words": sum(lengths),
        "words_by_slide": lengths,
    }


def assess(folder, row, replay, reviews=None):
    task, target, run = row["task"], row["target"], int(row["run"])
    packet = (folder / f"{task}-{target}.json").read_bytes()
    if (
        row["revision"] != REVISION
        or sha256(packet).hexdigest() != row["sha256"]
        or encode(messages(task, target, row.get("variant", ORIGINAL))) != packet
    ):
        raise ValueError(f"Packet revision or content mismatch in {folder}")
    if "error" in row:
        return {**row, "status": "error", "failed": ["request"]}
    artifact = (folder / f"{task}-{target}-{run}.txt").read_bytes()
    digest = sha256(artifact).hexdigest()
    text = artifact.decode().replace("\r\n", "\n")
    checks, details = poker(text, replay) if task == "poker" else deck(text, (reviews or {}).get(digest))
    details["answer_sha256"] = digest
    checks["finished"] = row["finish"] == "stop" and bool(text.strip())
    if target != CONTROL:
        checks["input within 10%"] = abs(row["prompt_tokens"] - target) <= target / 10
    checks["no reported reuse"] = not row["cached_tokens"]
    checks["no reported reasoning"] = not row["reasoning_tokens"]
    failed = [label for label, passed in checks.items() if not passed]
    status = "failed" if failed else "unchecked" if task == "poker" and not replay else "screened"
    first = row["first_visible_s"]
    rate = None
    if (
        first is not None
        and first < row["total_s"]
        and row["generated_tokens"] > 1
        and not row["reasoning_tokens"]
    ):
        rate = round((row["generated_tokens"] - 1) / (row["total_s"] - first), 2)
    return {**row, **details, "status": status, "failed": failed, "post_first_tps": rate}


def summarize(rows):
    # Charge the cost of failures to the same task, size and configuration only.
    successes = sum(r["status"] == "screened" for r in rows)
    finished = [r for r in rows if "error" not in r]
    scores = [r["grade"]["score"] for r in finished if r["grade"]["score"] is not None]

    def mid(field):
        values = [r[field] for r in finished if r[field] is not None]
        return round(median(values), 3) if values else None

    return {
        "attempts": len(rows),
        "screened": successes,
        "scored": len(scores),
        "mean_score": round(sum(scores) / len(scores), 2) if len(scores) == len(rows) else None,
        "errors": len(rows) - len(finished),
        "truncated": sum(r["finish"] == "length" for r in finished),
        "median_total_s": mid("total_s"),
        "median_first_visible_s": mid("first_visible_s"),
        "median_post_first_tps": mid("post_first_tps"),
        "seconds_per_screened": round(sum(r["total_s"] for r in rows) / successes, 3) if successes else None,
        "tokens_per_screened": sum(r["generated_tokens"] for r in rows) / successes
        if successes and len(finished) == len(rows)
        else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--wasi", type=Path, help="Opt into game replay with a CPython WASI build")
    parser.add_argument("--reviews", type=Path, help="Deck review decisions keyed by answer SHA-256")
    args = parser.parse_args()
    reviews = json.loads(args.reviews.read_text(encoding="utf-8")) if args.reviews else {}
    groups = {}
    with (args.folder / "runs.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = assess(args.folder, json.loads(line), args.wasi, reviews)
            groups.setdefault((row["task"], row["target"], row.get("variant", ORIGINAL)), []).append(row)
    report = [
        {"task": task, "target": size, "variant": variant, **summarize(rows), "runs": rows}
        for (task, size, variant), rows in groups.items()
    ]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
