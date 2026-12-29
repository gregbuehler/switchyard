"""Optional poker checks. Only run candidate programs inside the WASI guest."""

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def scripts():
    # Reference outcomes are intentionally independent of the model's QA receipts.
    yield (
        "retry and refill",
        (
            (
                "hold 1\ndeal AS AS 2C 3D 4H 5S 9D 8S TC JC\n"
                "deal 8H 2D TH 4S QH 9H JH 2H 4H 7H\n"
                "hold 6\nhold 1 3 3\nhold 5 1 3\nquit\n"
            ),
            ["ERROR"] * 4 + ["RESULT straight_flush 74"],
        ),
    )
    yield (
        "ace low and redraw",
        (
            (
                "deal AC 2D 4H 3H 9D 5D 7S 8C KD AD\nhold 4 3 2 1\n"
                "deal AH KH QH JH TH 7S 7C 9C 9S 5S\nhold\nquit\n"
            ),
            ["RESULT straight 33", "RESULT two_pair 35"],
        ),
    )
    # Keep all cards. Test ranking, award values and running balance together.
    hands = [
        ("2D 4C 6H 9S JS", "high", 25),
        ("2D 2C 6H 9S JS", "pair", 25),
        ("2D 2C 6H 6S JS", "two_pair", 27),
        ("2D 2C 2H 9S JS", "trips", 31),
        ("AD TC KH QS JS", "straight", 37),
        ("2D 4D 6D 9D JD", "flush", 46),
        ("2D 2C 2H JS JD", "full_house", 61),
        ("2D 2C 2H 2S JS", "quads", 83),
        ("AD TD KD QD JD", "straight_flush", 130),
    ]
    yield (
        "hand hierarchy",
        (
            "".join(f"deal {cards} 3C 5C 7C 8C 9C\nhold 1 2 3 4 5\n" for cards, _, _ in hands),
            [f"RESULT {rank} {balance}" for _, rank, balance in hands],
        ),
    )
    yield (
        "out of credits",
        (
            "deal AS 2S 3S 5D 8H TC JS 9D QD KH\nhold 1 2 3 4 5\n" * 14,
            [f"RESULT high {n}" for n in range(25, 0, -2)],
        ),
    )


def check(root, program):
    if not program:
        return evaluate(lambda _: None)
    # Fuel bounds guest instructions, but a blocking system call can outlast them.
    try:
        result = subprocess.run(
            [sys.executable, "-I", __file__, str(root)],
            input=program.encode(),
            stdout=subprocess.PIPE,
            timeout=45,
            check=True,
        )
    except subprocess.TimeoutExpired:
        return {"replay timeout": False}, {}
    return json.loads(result.stdout)


def evaluate(play):
    """Keep the four pass/fail scripts and probe individual behaviors independently."""

    def events(output):
        return re.findall(r"\b(?:RESULT [a-z_]+ -?\d+|ERROR)[ \t]*(?=\r?$)", output or "", re.MULTILINE)

    strict, probes, cases = {}, {}, {}
    for name, (commands, expected) in scripts():
        lines = [line.strip() for line in events(play(commands))]
        strict[name] = lines == expected
        if name == "hand hierarchy":
            probes["balance"] = len(lines) == len(expected) and all(
                a.split()[-1] == b.split()[-1] for a, b in zip(lines, expected)
            )
            for deal, result in zip(commands.splitlines()[::2], expected):
                rank = result.split()[1]
                cases[rank] = (deal, "hold 1 2 3 4 5", rank)
        elif name == "ace low and redraw":
            cases["ace low"] = (*commands.splitlines()[:2], "straight")
            probes["second round"] = len(lines) == 2 and all(line.startswith("RESULT ") for line in lines)
        elif name == "out of credits":
            probes["broke"] = strict[name]

    def ranks(skip_deal=False, skip_hold=False):
        results = {}
        for label, (deal, hold, rank) in cases.items():
            if skip_deal:
                deal = deal.removeprefix("deal ")
            if skip_hold:
                hold = hold.removeprefix("hold ")
            observed = events(play(f"{deal}\n{hold}\nquit\n"))
            results[label] = len(observed) == 1 and observed[0].startswith(f"RESULT {rank} ")
        return results

    standard = ranks()
    probes.update(standard)
    if not any(standard.values()):
        # A prompt like input("hold ") can hide a working evaluator behind a different CLI.
        # These counts never replace the results for the required commands.
        probes["alternate_inputs"] = {
            "bare positions": sum(ranks(skip_hold=True).values()),
            "bare cards and positions": sum(ranks(skip_deal=True, skip_hold=True).values()),
        }

    deal = "deal 8H 2D TH 4S QH 9H JH 2H 4H 7H\n"

    def cards(output):
        return re.findall(r"\b[2-9TJQKA][CDHS]\b", output or "")

    # Input is piped, so terminal echo cannot supply the expected cards.
    end = play(deal + "quit\n")
    probes["exit"] = end is not None and not events(end) and bool(cards(end))
    probes["initial hand"] = cards(end)[-5:] == deal.split()[1:6]
    for label, move, expected in (
        ("keep all", "hold 1 2 3 4 5", "8H 2D TH 4S QH"),
        ("replace all", "hold", "9H JH 2H 4H 7H"),
        ("refill order", "hold 5 1 3", "8H 9H TH JH QH"),
    ):
        output = play(deal + move + "\nquit\n")
        shown = cards(output)
        probes[label] = len(shown) >= 10 and shown[-5:] == expected.split()
        if label == "keep all":
            lines = events(output)
            probes["result"] = len(lines) == 1 and lines[0].startswith("RESULT ")
    for label, moves, errors in (
        ("wrong phase", "hold 1\n" + deal, 1),
        ("duplicate deal", deal.replace("8H", "2D") + deal, 1),
        ("invalid hold", deal + "hold 6\nhold 1 1\n", 2),
    ):
        observed = [line.strip() for line in events(play(moves + "hold 5 1 3\nquit\n"))]
        probes[label] = observed == ["ERROR"] * errors + ["RESULT straight_flush 74"]
    return strict, probes


class Replay:
    def __init__(self, root):
        import wasmtime as wasm

        self.root = root
        config = wasm.Config()
        config.consume_fuel = True
        self.engine = wasm.Engine(config)
        self.module = wasm.Module.from_file(self.engine, str(root / "python.wasm"))
        self.linker = wasm.Linker(self.engine)
        self.linker.define_wasi()
        if self.execute("import random; print(input())", "ready\n") != "ready\n":
            raise RuntimeError("Check the CPython WASI build and standard library")

    def execute(self, program, commands):
        import wasmtime as wasm

        output = bytearray()

        def write(chunk):
            output.extend(chunk[: max(0, 65537 - len(output))])
            return len(chunk)

        with tempfile.TemporaryDirectory() as tmp, wasm.Store(self.engine) as store:
            store.set_limits(memory_size=96 << 20)
            store.set_fuel(2_000_000_000)
            guest = wasm.WasiConfig()
            guest.argv = ["python", "-B", "-S", "-c", program]
            guest.env = [("PYTHONHOME", "/")]
            guest.preopen_dir(str(self.root / "lib"), "/lib", fs_mutable=False)
            stdin = Path(tmp) / "input"
            stdin.write_bytes(commands.encode())
            guest.stdin_file = str(stdin)
            guest.stdout_custom = write
            store.set_wasi(guest)
            instance = self.linker.instantiate(store, self.module)
            try:
                instance.exports(store)["_start"](store)
            except wasm.ExitTrap as exc:
                if exc.code != 0:
                    return None
            except (wasm.Trap, wasm.WasmtimeError):
                return None
        if len(output) <= 65536:
            return output.decode("utf-8", "replace")
        return None

    def check(self, program):
        return evaluate(lambda commands: self.execute(program, commands))


if __name__ == "__main__":
    guest = Replay(Path(sys.argv[1]))
    print(json.dumps(guest.check(sys.stdin.buffer.read().decode())))
