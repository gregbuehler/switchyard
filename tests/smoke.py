"""Run after dotnet build -c Release and downloading the README fixture."""
import hashlib
import json
from pathlib import Path
import subprocess
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
CLI = ["dotnet", str(ROOT / "src/Switchyard/bin/Release/net10.0/Switchyard.dll")]
MODEL = ROOT / "models/stories15M-q8_0.gguf"
PROMPT = "Once upon a time"
EXPECTED = ", there was a little girl named Lily. She loved to play outside in the sunshine. One day,"


def run(*args):
    return subprocess.check_output(CLI + list(args), cwd=ROOT, text=True, timeout=30)


def post(root, prompt, limit, stream=False, body_size=0):
    body = dict(model="stories15m", messages=[dict(role="user", content=prompt)],
                temperature=0, max_completion_tokens=limit, stream=stream)
    request = Request(root + "/v1/chat/completions", json.dumps(body).encode().ljust(body_size),
                      headers={"Content-Type": "application/json"})
    return urlopen(request, timeout=10)


def status(root):
    with urlopen(root + "/switchyard/v1/status", timeout=5) as response:
        return json.load(response)


def check_cancel(root, phase, prompt, limit):
    with post(root, prompt, limit, stream=True) as response:
        assert b'"role":"assistant"' in response.readline()
        assert not response.readline().strip()
        if phase == "decode":
            assert b'"content"' in response.readline()
        sample = status(root)
        assert sample["phase"] == phase, sample
        assert sample["completionTokens"] < limit
        try:
            with post(root, PROMPT, 1):
                raise AssertionError("The occupied slot accepted another generation")
        except HTTPError as error:
            assert error.code == 429 and json.load(error)["error"]["code"] == "server_busy"

    # Closing the unfinished response must release the slot before the limit.
    deadline = time.monotonic() + 5
    while (sample := status(root))["phase"] != "idle":
        assert time.monotonic() < deadline, sample
        time.sleep(.01)
    assert sample["completionTokens"] < limit, sample
    with post(root, PROMPT, 24) as recovered:
        result = json.load(recovered)
        assert result["choices"][0]["message"]["content"] == EXPECTED
        assert result["usage"] == dict(prompt_tokens=5, completion_tokens=24, total_tokens=29)


def main():
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest() == "2eda49203f2f044f3dddf29a7dd7cc861ef5a0340f518a19613d73ba6d9c06b6"
    assert run(str(MODEL), PROMPT, "24") == EXPECTED + "\n"
    assert run("run", MODEL.stem, PROMPT) == EXPECTED + "\n"
    for mode in ("--lookup", "--adaptive-lookup"):
        assert run("run", MODEL.stem, PROMPT, mode) == EXPECTED + "\n"
    profile = run("bench", MODEL.stem, PROMPT, "--max-tokens", "24", "--runs", "2", "--profile")
    assert profile.count("all 24 IDs match warm-up") == 2
    assert profile.count("steps 1-23 ") == 2
    with subprocess.Popen(CLI + ["serve", str(MODEL), "--port", "0", "--monitor",
                                 "--model-id", "stories15m"], stderr=subprocess.PIPE, text=True) as server:
        try:
            for line in server.stderr:
                if line.startswith("Serving "):
                    root = line.split()[-1]
                    break
                print(line.strip())
            else:
                raise RuntimeError("Service stopped before readiness")
            with urlopen(root + "/v1/models", timeout=5) as response:
                assert json.load(response)["data"][0]["id"] == "stories15m"
            assert run("run", "stories15m", PROMPT, "--remote", root) == EXPECTED + "\n"
            # Whitespace isolates the HTTP boundary from the fixture's small token window.
            with post(root, PROMPT, 24, body_size=1024 * 1024) as response:
                assert json.load(response)["choices"][0]["message"]["content"] == EXPECTED
            try:
                with post(root, PROMPT, 24, body_size=1024 * 1024 + 1):
                    raise AssertionError("Accepted an oversized request")
            except HTTPError as error:
                assert error.code == 413
            check_cancel(root, "prefill", " A" * 115, 4)
            check_cancel(root, "decode", PROMPT, 115)
            print("CLI, JSON, early streaming, busy slot, disconnects and recovery passed.")
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == "__main__":
    main()
