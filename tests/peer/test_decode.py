"""Offline checks for the published C# completion samples."""

from pathlib import Path
import unittest

from compare_decode import load, summarize

SAMPLES = Path(__file__).resolve().parents[2] / "docs/benchmarks/decode"


class DecodeComparisonTests(unittest.TestCase):
    def test_windows_groups(self):
        result = summarize(load(SAMPLES / "windows.jsonl"))
        self.assertEqual({6}, {r["samples"] for r in result.values()})

    def test_mac_groups_allow_a_separate_fp32_completion(self):
        series = [load(SAMPLES / f"mac-{n}.jsonl") for n in range(1, 4)]
        result = summarize(*series)
        self.assertEqual({18}, {r["samples"] for r in result.values()})

    def test_warmup_does_not_affect_medians(self):
        rows = load(SAMPLES / "windows.jsonl")
        original = summarize(rows)
        for row in rows:
            if row["round"] == 0:
                row.update(first_ms=1000, last_ms=2000, decode_tps=256)
        self.assertEqual(original, summarize(rows))

    def test_rejects_unmatched_or_inconsistent_samples(self):
        rows = load(SAMPLES / "windows.jsonl")
        for change in [dict(answer_sha256="a" * 64), dict(prompt_sha256="b" * 64), dict(tokens=256),
                       dict(first_ms=0), dict(decode_tps=0), dict(chunks=3), dict(position=1)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                summarize(rows[:-1] + [dict(rows[-1], **change)])
        with self.assertRaises(ValueError):
            summarize(rows[1:])
        with self.assertRaises(ValueError):
            summarize(rows, load(SAMPLES / "mac-1.jsonl"))


if __name__ == "__main__":
    unittest.main()
