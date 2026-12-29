"""Offline regression tests for the prompts, SSE collector and checks."""

import io
import os
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from compare import compare
from fixtures import (
    CONTROL,
    DECISIONS,
    EVEN_PACING,
    ORIGINAL,
    REVISION,
    RULES,
    SIZES,
    messages,
)
from replay import Replay, evaluate
from rubric import REVIEW
from run import encode, read_stream
from score import assess, deck, poker, summarize

REFERENCE = Path(__file__).parent / "reference"
PROGRAM = (REFERENCE / "poker.py").read_text(encoding="utf-8")
GAME = "```python\n" + PROGRAM + "```"
SLIDES = (REFERENCE / "deck.md").read_text(encoding="utf-8")


class Fixtures(unittest.TestCase):
    def test_speedup_requires_the_same_output_and_work(self):
        key = ("deck", 4096, ORIGINAL, 1)
        base = {
            "engine": "before",
            "finish": "stop",
            "model": "fixed",
            "sha256": "input",
            "answer_sha256": "answer",
            "limit": 4096,
            "generated_tokens": 750,
            "prompt_tokens": 4117,
            "failed": ["spoken length"],
            "cached_tokens": None,
            "reasoning_tokens": 0,
            "first_visible_s": 16,
            "total_s": 48,
        }

        def pair(**changes):
            trial = dict(base, engine="after", first_visible_s=8, total_s=32)
            return compare({key: base}, {key: {**trial, **changes}})["pairs"][0]

        self.assertEqual(pair()["first_visible_s_speedup"], 2)
        self.assertEqual(pair()["total_s_speedup"], 1.5)
        for change in (
            {"answer_sha256": "edited"},
            {"generated_tokens": 749},
            {"prompt_tokens": 4116},
            {"cached_tokens": 1},
            {"reasoning_tokens": 3},
            {"failed": ["finished"]},
            {"error": "timeout"},
        ):
            self.assertIsNone(pair(**change)["total_s_speedup"])
        with self.assertRaises(ValueError):
            pair(limit=1024)
        with self.assertRaises(ValueError):
            pair(sha256="other")
        with self.assertRaises(ValueError):
            compare({}, {key: base})
        missing = ("deck", CONTROL, ORIGINAL, 1)
        all_cases = {key: base, missing: base}
        with self.assertRaises(ValueError):
            compare(all_cases, {key: base})
        partial = compare(all_cases, {key: base}, allow_subset=True)
        self.assertEqual(partial["unused_baselines"], [list(missing)])

    def test_alternate_inputs_never_earn_credit(self):
        def bare_positions(commands):
            if commands.startswith("deal 2D 4C 6H 9S JS") and "\n1 2 3 4 5\n" in commands:
                return "RESULT high 25\n"
            return "ERROR\n"

        strict, probes = evaluate(bare_positions)
        self.assertFalse(any(strict.values()))
        self.assertFalse(probes["high"])
        self.assertEqual(probes["alternate_inputs"], {"bare positions": 1, "bare cards and positions": 0})

    def test_4k_baseline_packets(self):
        for task, digest in (
            ("poker", "963465900ac40321aed0a4296bb1c296cc66e39bc00d9028dc2414ea06e251b9"),
            ("deck", "57259733ee1451f5f3ca73386178e0880a99b39f9cc956c759796f695d6711b8"),
        ):
            self.assertEqual(sha256(encode(messages(task, 4096))).hexdigest(), digest)

    def test_pacing_changes_exactly_one_digit(self):
        for size in [CONTROL, *SIZES]:
            base = encode(messages("deck", size))
            trial = encode(messages("deck", size, EVEN_PACING))
            self.assertEqual(base.count(b"[50s]"), 1)
            self.assertEqual(base.replace(b"[50s]", b"[60s]"), trial)
        with self.assertRaises(ValueError):
            messages("poker", CONTROL, EVEN_PACING)

    def test_control_preserves_the_assignment(self):
        for task, records in (("poker", RULES), ("deck", DECISIONS)):
            short = messages(task, CONTROL)
            long = messages(task, 4096)
            self.assertEqual(short[0], long[0])
            prefix, suffix = short[1]["content"].split("\n\n".join(records))
            self.assertTrue(long[1]["content"].startswith(prefix))
            self.assertTrue(long[1]["content"].endswith(suffix))
            self.assertNotIn("Trial 1 |", short[1]["content"])
            self.assertNotIn("#1 |", short[1]["content"])

    def test_missing_evidence_stays_pending(self):
        game = poker(GAME)[1]["grade"]
        self.assertEqual((game["points"], game["pending"], game["score"]), (15, 85, None))
        slides = deck(SLIDES)[1]["grade"]
        self.assertEqual((slides["points"], slides["pending"], slides["score"]), (75, 25, None))
        review = dict.fromkeys(REVIEW, True)
        self.assertEqual(deck(SLIDES, review)[1]["grade"]["score"], 100)
        self.assertEqual(deck(SLIDES, {**review, "flow": False})[1]["grade"]["score"], 95)
        swapped = SLIDES.replace("18,000", "TEMP").replace("9,000", "18,000").replace("TEMP", "9,000")
        self.assertEqual(deck(swapped, review)[1]["grade"]["breakdown"]["budget"]["points"], 10)
        with self.assertRaises(ValueError):
            deck(SLIDES, {"ownership": True})
        with self.assertRaises(ValueError):
            deck(SLIDES, {**review, "flow": "yes"})

    def test_size_and_spread(self):
        for task, decisions in (("poker", RULES), ("deck", DECISIONS)):
            previous = 0
            for size in SIZES:
                history = messages(task, size)
                self.assertEqual(messages(task, size), history)
                text = history[-1]["content"]
                self.assertGreater(len(text), previous * 1.5)
                previous = len(text)
                # Keep the frozen packets replayable against older 64 KiB servers.
                self.assertLess(len(encode(history)) + 1024, 65536)
                for memo, center in zip(decisions, (0.1, 0.5, 0.9)):
                    self.assertEqual(text.count(memo), 1)
                    self.assertAlmostEqual(text.index(memo) / len(text), center, delta=0.2)
                self.assertNotIn("CHECK B full_house 42", text)
                self.assertNotIn("30,000", text)

    def test_reference_and_mistakes(self):
        self.assertTrue(all(poker(GAME)[0].values()))
        self.assertTrue(all(deck(SLIDES)[0].values()))
        _, details = deck(SLIDES)
        for label in ("- Notes:", "*Notes:", "**Notes**:", "**Notes:**", "_Speaker notes:_"):
            checks, formatted = deck(SLIDES.replace("Notes:", label))
            self.assertFalse(checks["bullets and notes"])
            self.assertEqual(formatted["spoken_words"], details["spoken_words"])
        repeated = SLIDES.replace("Notes:", "Notes: Extra sentence.\nNotes:", 1)
        self.assertFalse(deck(repeated)[0]["bullets and notes"])
        self.assertEqual(deck(repeated)[1]["spoken_words"], details["spoken_words"] + 2)
        wrong = GAME.replace("straight_flush 74", "straight_flush 75")
        self.assertFalse(poker(wrong)[0]["QA receipts"])
        for bad in ("", GAME[:-3], GAME + GAME, "# comments", "```python\n# text\n```"):
            self.assertFalse(all(poker(bad)[0].values()))
        for bad in (
            "",
            SLIDES * 2,
            SLIDES.replace("[55s]", "[50s]"),
            SLIDES.replace("Notes:", "Text:"),
            SLIDES.replace("18,000", "8,000"),
            SLIDES.replace("day 60", "day 90"),
            SLIDES.replace("confidential", "public"),
        ):
            self.assertFalse(all(deck(bad)[0].values()))

    def test_reports(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            packet = encode(messages("deck", 4096))
            (folder / "deck-4096.json").write_bytes(packet)
            (folder / "deck-4096-1.txt").write_text(SLIDES, encoding="utf-8")
            row = {
                "revision": REVISION,
                "task": "deck",
                "target": 4096,
                "run": 1,
                "finish": "stop",
                "sha256": sha256(packet).hexdigest(),
                "prompt_tokens": 4110,
                "generated_tokens": 1201,
                "cached_tokens": 0,
                "reasoning_tokens": None,
                "first_visible_s": 10,
                "total_s": 30,
            }
            good = assess(folder, row, None)
            self.assertEqual(good["status"], "screened")
            self.assertEqual(good["post_first_tps"], 60)
            self.assertIsNone(summarize([good])["mean_score"])
            reviews = {good["answer_sha256"]: dict.fromkeys(REVIEW, True)}
            reviewed = assess(folder, row, None, reviews)
            self.assertEqual(summarize([reviewed])["mean_score"], 100)
            for invalid in ({"cached_tokens": 50}, {"reasoning_tokens": 1}, {"prompt_tokens": 512}):
                self.assertEqual(assess(folder, {**row, **invalid}, None)["status"], "failed")
            cut = assess(folder, dict(row, finish="length"), None)
            self.assertIsNone(summarize([cut])["seconds_per_screened"])
            self.assertEqual(summarize([cut, good])["tokens_per_screened"], 2402)
            error = assess(folder, dict(row, error="timeout"), None)
            summary = summarize([cut, good, error])
            self.assertEqual(summary["seconds_per_screened"], 90)
            self.assertIsNone(summary["tokens_per_screened"])
            with self.assertRaises(ValueError):
                assess(folder, dict(row, sha256="bad"), None)
            (folder / "deck-4096-1.txt").write_bytes((SLIDES + "\n").encode())
            self.assertIsNone(assess(folder, row, None, reviews)["grade"]["score"])

            # A control has no numeric size band. Its example still has to match the declared variant.
            packet = encode(messages("deck", CONTROL, EVEN_PACING))
            (folder / "deck-control.json").write_bytes(packet)
            (folder / "deck-control-1.txt").write_bytes(SLIDES.encode())
            trial = dict(row, target=CONTROL, prompt_tokens=651, sha256=sha256(packet).hexdigest())
            with self.assertRaises(ValueError):
                assess(folder, trial, None)
            trial["variant"] = EVEN_PACING
            self.assertEqual(assess(folder, trial, None)["status"], "screened")

    @patch("run.time.perf_counter", side_effect=[20, 35])
    def test_visible_time_and_usage(self, _):
        events = (
            b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"Ace"}}]}\n\n'
            b'data: {"choices":[{"delta":{"content":"s"}}]}\n\n'
            b'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n'
            b'data: {"choices":[],"usage":{"prompt_tokens":8210,"completion_tokens":2}}\n\n'
            b"data: [DONE]\n\n"
        )
        text, row = read_stream(io.BytesIO(events), 15)
        self.assertEqual((text, row["first_visible_s"], row["total_s"]), ("Aces", 5, 20))
        self.assertIsNone(row["cached_tokens"])
        self.assertEqual(row["finish"], "length")
        for stream in (b"", b"data: [DONE]\n", b'data: {"error":{"message":"failed"}}\n'):
            with self.assertRaises(ValueError):
                read_stream(io.BytesIO(stream), 0)

    @unittest.skipUnless(os.environ.get("SWITCHYARD_WASI"), "Optional CPython WASI guest")
    def test_guest(self):
        replay = Replay(Path(os.environ["SWITCHYARD_WASI"]))
        checks, details = poker(GAME, replay.root)
        self.assertTrue(all(checks.values()))
        self.assertTrue(details["replayed"])
        self.assertEqual(details["grade"]["score"], 100)
        broken = PROGRAM.replace("credits -= 2", "credits -= 3")
        strict, probes = replay.check(broken)
        self.assertFalse(any(strict.values()))
        self.assertTrue(probes["ace low"])
        self.assertFalse(probes["balance"])
        self.assertIsNone(replay.execute("while True: pass", ""))
        self.assertIsNone(replay.execute("print('a' * 70000)", ""))


if __name__ == "__main__":
    unittest.main()
