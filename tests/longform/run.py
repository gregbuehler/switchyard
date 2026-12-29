"""Collect long-context completions from a local OpenAI-compatible server."""

import argparse
import json
import time
from hashlib import sha256
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from fixtures import CONTROL, EVEN_PACING, ORIGINAL, REVISION, SIZES, messages


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def read_stream(stream, start):
    parts = []
    first = finish = usage = None
    for line in stream:
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        if "error" in event:
            raise ValueError(str(event["error"]))
        if event.get("usage"):
            usage = event["usage"]
        for choice in event.get("choices", []):
            text = choice.get("delta", {}).get("content")
            if text:
                if first is None:
                    first = time.perf_counter() - start
                parts.append(text)
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
    else:
        raise ValueError("SSE stream ended before [DONE]")
    if not usage or not finish:
        raise ValueError("Missing usage or finish_reason")
    elapsed = time.perf_counter() - start
    return "".join(parts), {
        "first_visible_s": first,
        "total_s": elapsed,
        "finish": finish,
        "prompt_tokens": usage["prompt_tokens"],
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "generated_tokens": usage["completion_tokens"],
        "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
    }


def request(args, history, limit):
    body = encode(
        {
            "messages": history,
            "model": args.model,
            "stream": True,
            "temperature": 0,
            "stream_options": {"include_usage": True},
            "max_tokens": limit,
            "cache_prompt": False,
        }
    )
    req = Request(
        f"http://127.0.0.1:{args.port}/v1/chat/completions", body, {"Content-Type": "application/json"}
    )
    start = time.perf_counter()
    try:
        with urlopen(req, timeout=args.timeout) as stream:
            return read_stream(stream, start)
    except HTTPError as exc:
        raise ValueError(f"HTTP {exc.code}: {exc.read(1024)!r}") from exc


def collect(args):
    args.out.mkdir(parents=True, exist_ok=False)
    if not args.prepare:
        request(args, [{"role": "user", "content": "Reply with OK."}], 8)
    for size in args.sizes:
        for task in args.tasks:
            history = messages(task, size, args.variant)
            stem = f"{task}-{size}"
            packet = encode(history)
            (args.out / f"{stem}.json").write_bytes(packet)
            if args.prepare:
                continue
            for run in range(1, args.runs + 1):
                name = f"{stem}-{run}"
                print(f"Starting {name}", flush=True)
                row = {
                    "revision": REVISION,
                    "variant": args.variant,
                    "engine": args.engine,
                    "model": args.model,
                    "task": task,
                    "target": size,
                    "run": run,
                    "limit": args.max_tokens,
                    "sha256": sha256(packet).hexdigest(),
                }
                start = time.perf_counter()
                try:
                    text, timing = request(args, history, args.max_tokens)
                    row.update(timing)
                    (args.out / f"{name}.txt").write_bytes(text.encode("utf-8"))
                except (OSError, HTTPException, ValueError, KeyError) as exc:
                    row.update(error=str(exc), total_s=time.perf_counter() - start)
                with (args.out / "runs.jsonl").open("a", encoding="utf-8") as report:
                    report.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--engine", help="Engine revision and configuration label")
    parser.add_argument("--model", help="Served model ID")
    parser.add_argument("--tasks", nargs="+", choices=["poker", "deck"], default=["poker", "deck"])
    parser.add_argument(
        "--variant",
        choices=[ORIGINAL, EVEN_PACING],
        default=ORIGINAL,
        help="The deck-only even-pacing variant changes the example heading to 60s.",
    )
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=lambda s: CONTROL if s == CONTROL else int(s),
        choices=[CONTROL, *SIZES],
        default=[4096, 8192],
        help="Use control to keep the binding memos and omit all archive records.",
    )
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--prepare", action="store_true", help="Write only the input messages, offline")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not args.prepare and not (args.engine and args.model):
        parser.error("supply --engine and --model to collect results")
    if args.variant == EVEN_PACING and args.tasks != ["deck"]:
        parser.error("even-pacing requires --tasks deck")
    if min(args.max_tokens, args.runs, args.timeout) <= 0:
        parser.error("limit, repetitions and timeout must be positive")
    if len(set(args.sizes)) != len(args.sizes) or len(set(args.tasks)) != len(args.tasks):
        parser.error("duplicate task or size")
    collect(args)


if __name__ == "__main__":
    main()
