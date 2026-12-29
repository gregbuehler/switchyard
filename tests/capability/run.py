"""Run a frozen capability partition through a loopback Chat Completions API."""
import argparse
import json
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from cases import cases, grade, parse_object, canonical, digest

TOOLS = [{"type": "function", "function": {
    "name": "get_"+field, "description": f"Get the current {field} for one inventory item.",
    "parameters": {"type": "object", "properties": {"item": {"type": "string"}},
                   "required": ["item"], "additionalProperties": False}
}} for field in ("zone", "quantity", "rack")]


def submit(port, payload):
    data = canonical(payload).encode()
    request = Request(f"http://127.0.0.1:{port}/v1/chat/completions", data,
                      headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=1800) as response:
            return json.load(response)
    except HTTPError as exc:
        # Malformed tool output can be rejected before a completion is returned.
        error = json.loads(exc.read())["error"]
        if error.get("code") == "invalid_tool_call":
            return {"invalid_tool_call": True}
        raise


def tool_reply(case, message):
    calls = message.get("tool_calls")
    if not isinstance(calls, list) or len(calls) != 1:
        return None
    try:
        call = calls[0]
        if call["type"] != "function" or not isinstance(call["id"], str) or not call["id"]:
            return None
        fn = call["function"]
        actual = dict(name=fn["name"], arguments=parse_object(fn["arguments"]))
        if canonical(actual) != canonical(case.answer):
            return None
        # Scripted data only. Never dispatch a function named by the model.
        return [{"role": "assistant", "content": "", "tool_calls": calls},
                {"role": "tool", "tool_call_id": call["id"], "content": case.followup}]
    except (ValueError, TypeError, KeyError, RecursionError):
        return None


def fingerprint(case, limit):
    return digest(canonical([case.fingerprint(), limit, TOOLS if case.category == "tool" else []]))


def attempt(case, model, limit, send):
    messages = [{"role": "user", "content": case.prompt}]
    payload = dict(messages=messages, model=model, stream=False, temperature=0,
                   max_tokens=limit, cache_prompt=True)
    if case.category == "tool":
        payload["tools"] = TOOLS
    turns = []
    failure = None
    for index in range(2 if case.followup else 1):
        start = time.perf_counter()
        result = send(payload)
        elapsed = time.perf_counter() - start
        if result.get("invalid_tool_call"):
            turns.append(dict(seconds=elapsed, finish="invalid_tool_call"))
            failure = "invalid_tool_call"
            break
        choice = result["choices"][0]
        message = choice["message"]
        usage = result["usage"]
        turns.append(dict(seconds=elapsed, finish=choice["finish_reason"],
                          prompt=usage["prompt_tokens"], output=usage["completion_tokens"],
                          cached=usage.get("prompt_tokens_details", {}).get("cached_tokens"),
                          answer_sha256=digest(canonical(message))))
        if choice["finish_reason"] == "length":
            failure = "truncated"
            break
        if case.category == "tool" and index == 0:
            reply = tool_reply(case, message)
            if not reply or choice["finish_reason"] != "tool_calls":
                failure = "tool_call"
                break
            messages.extend(reply)
            continue
        text = message.get("content")
        if choice["finish_reason"] != "stop" or message.get("tool_calls") or not isinstance(text, str):
            failure = "unexpected_response"
            break
        if index:
            failure = None if text.strip() == case.final else "followup"
        else:
            failure = grade(case, text)
        if failure:
            break
        if case.category == "workflow" and index == 0:
            messages.extend([{"role": "assistant", "content": text}, {"role": "user", "content": case.followup}])
    return dict(key=case.key, family=case.family, split=case.split, category=case.category,
                fingerprint=fingerprint(case, limit),
                limit=limit, failure=failure, turns=turns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=19147)
    parser.add_argument("--model", default="bench")
    parser.add_argument("--engine", required=True)
    parser.add_argument("--split", required=True, choices=("dev", "hold", "context"))
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--per-category", type=int, help="Evenly spaced smoke sample from the development partition")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.max_tokens < 1:
        parser.error("Use a positive --max-tokens")
    if args.per_category is not None and (args.per_category <= 0 or args.split != "dev"):
        parser.error("Use a positive --per-category on dev only")
    tasks = list(cases(args.split))
    if args.per_category:
        subset = []
        for category in dict.fromkeys(t.category for t in tasks):
            group = [t for t in tasks if t.category == category]
            count = min(len(group), args.per_category)
            subset.extend(group[i*(len(group)-1)//max(1, count-1)] for i in range(count))
        tasks = subset
    with args.out.open("x", encoding="utf-8") as out:
        for n, task in enumerate(tasks, 1):
            row = attempt(task, args.model, args.max_tokens, lambda payload: submit(args.port, payload))
            row.update(engine=args.engine, model=args.model)
            print(json.dumps(row), file=out, flush=True)
            elapsed = sum(turn["seconds"] for turn in row["turns"])
            print(f"{n}/{len(tasks)} {task.key} {row['failure'] or 'pass'} {elapsed:.2f}s", flush=True)


if __name__ == "__main__":
    main()
