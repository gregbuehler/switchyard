"""Run an opt-in Pi CLI read/edit/verify task against a loopback Coder service."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pi", default="pi", help="Pi executable on PATH or absolute path")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--model", default="coder")
    parser.add_argument("--cache-fix", action="store_true",
                        help="Repair a seeded page limit in a pinned copy of PromptCache.cs")
    args = parser.parse_args()
    provider = {
        "baseUrl": f"http://127.0.0.1:{args.port}/v1",
        "api": "openai-completions",
        "apiKey": "local",
        "models": [{
            "id": args.model,
            "contextWindow": 262144,
            "maxTokens": 256,
            "reasoning": False,
            "input": ["text"],
            "samplingParams": {"temperature": 0},
            "compat": {"supportsStore": False, "supportsDeveloperRole": False,
                       "supportsReasoningEffort": False, "supportsUsageInStreaming": True},
        }],
    }

    with tempfile.TemporaryDirectory(prefix="pi-switchyard-") as temp:
        root = Path(temp)
        config, workspace = root / "agent", root / "fixture"
        config.mkdir()
        workspace.mkdir()
        (config / "models.json").write_text(json.dumps({"providers": {"switchyard": provider}}))
        source = "public static class Fees { public static int Total(int price, int count) => price + count; }\n"
        name = "Fees.cs"
        expected = source.replace("price + count", "price * count")
        task = "Read Fees.cs. Total must multiply price by count. Replace only the wrong operator"
        if args.cache_fix:
            name = "PromptCache.cs"
            path = "e1b1db290e1358b531e99a5e9b3c6abb4a286827:src/Switchyard/Runtime/PromptCache.cs"
            expected = subprocess.check_output(["git", "show", path], cwd=Path(__file__).resolve().parents[1]).decode()
            if expected.count(", 1, 512);") != 1:
                raise ValueError("Unexpected page size formula")
            source = expected.replace(", 1, 512);", ", 1, 1024);")
            task = ("Read PromptCache.cs. The page size must never exceed 512 positions. "
                    "Fix only the incorrect upper bound in the constructor")
        target = workspace / name
        target.write_bytes(source.encode("utf-8"))
        guard = root / "guard.mjs"
        guard.write_text("""
export default function (pi) {
  let calls = 0
  pi.on("tool_call", async (event) => {
    if (++calls > 6 || !["read", "edit"].includes(event.toolName) || event.input.path !== "Fees.cs")
      return { block: true, reason: "Only Fees.cs is in the fixture.", terminate: true }
  })
}
""".replace("Fees.cs", name))
        command = [
            args.pi, "--offline", "--agent-dir", str(config), "--no-session",
            "--no-context-files", "--no-extensions", "--no-skills", "--no-mcp",
            "--extension", str(guard), "--tools", "read,edit",
            "--provider", "switchyard", "--model", args.model, "--thinking", "off",
            "--system-prompt", "You are a coding assistant. Use relative paths. Use read, edit, "
            "then read in that order, once each. Stop after verification. Do not add tests or other code.",
            "--mode", "json", "-p", task + f" using edit, read {name} to verify the change, then reply DONE.",
        ]
        start = time.monotonic()
        run = subprocess.run(command, cwd=workspace, capture_output=True, text=True, timeout=240, check=True)
        events = [json.loads(line) for line in run.stdout.splitlines() if line.strip()]
        actions = [event for event in events if event["type"] == "tool_execution_end"]
        names = [event["toolName"] for event in actions]
        replies = [event["message"] for event in events if event["type"] == "message_end"
                   and event["message"]["role"] == "assistant"]
        finishes = [reply["stopReason"] for reply in replies]
        print(f"{time.monotonic() - start:.1f}s, tools {names}, finishes {finishes}")
        # Never build or execute model-written code.
        if names != ["read", "edit", "read"] or any(event["isError"] for event in actions):
            raise SystemExit("Unexpected or failed tool sequence")
        if target.read_bytes() != expected.encode("utf-8"):
            raise SystemExit("File differs from the exact expected edit")
        if finishes != ["toolUse", "toolUse", "toolUse", "stop"]:
            raise SystemExit("Unexpected assistant finish")
        print("Passed exact edit and completed tool exchange")


if __name__ == "__main__":
    main()
