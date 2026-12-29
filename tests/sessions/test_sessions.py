"""Offline checks for the session collector and comparison rules."""

import json
import unittest
from unittest.mock import patch
from pathlib import Path

from compare import compare, load
from paired import paired
from run import payload, prefill_sample, requests, stream_response


class ReplayTests(unittest.TestCase):
    def test_prefill_sample_subtracts_warmup_and_prior_turns(self):
        def status(positions, uploads):
            return dict(instanceId="one", phase="prefill",
                        cuda=dict(attentionTokens=positions, deviceAssignments=positions * 2,
                                  hostAssignments=positions, kvExpertBytes=512, streamedBytes=uploads))

        initial, now = status(96, 128), status(576, 256)
        self.assertEqual(prefill_sample(initial, now, 48, 10.1234),
                         dict(seconds=10.123, new_positions=10, gpu_assignments=960,
                              cpu_assignments=480, kv_expert_bytes=512, expert_upload_bytes=128))
        self.assertIsNone(prefill_sample(initial, dict(now, phase="decode"), 48, 15))
        with self.assertRaises(ValueError):
            prefill_sample(initial, dict(now, instanceId="two"), 48, 15)

    def test_history_only_appends_and_preserves_read_answer(self):
        with patch("run.packet", return_value="test source"):
            stages = list(requests(32))
        self.assertEqual(8, len(stages))
        prior = []
        for name, messages, expected in stages:
            self.assertEqual(prior, messages[:len(prior)])
            self.assertEqual("user", messages[-1]["role"])
            if expected is None:
                self.assertEqual({"role": "assistant", "content": answer}, messages[-2])
            else:
                answer = expected
            prior = messages
        self.assertTrue(json.loads(payload(prior, "bench"))["cache_prompt"])

    def test_usage_after_finish_and_empty_initial_delta(self):
        rows = [
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"content": "51"}}]},
            {"choices": [{"delta": {"content": "2"}, "finish_reason": "stop"}]},
            {"usage": {"prompt_tokens": 10, "completion_tokens": 4}, "timings": {"cache_n": 7}},
        ]
        lines = [b"data: " + json.dumps(r).encode() for r in rows]
        with patch("run.time.perf_counter", side_effect=[11, 12, 13]):
            text, row = stream_response(lines + [b"data: [DONE]"], 10)
        self.assertEqual("512", text)
        self.assertEqual((1, 3, 7, 4, 2), tuple(row[k] for k in ("first_s", "total_s", "cached", "output", "events")))
        with self.assertRaises(ValueError):
            stream_response(lines, 10)

    def test_checked_in_session_includes_the_two_matching_stock_stages(self):
        captures = Path(__file__).resolve().parents[2] / "docs/benchmarks/sessions"
        stock = load(captures / "stock-8.jsonl")
        standard = load(captures / "switchyard-32.jsonl")
        self.assertEqual([], compare(standard, stock, prefix=True)["changed_answers"])
        peer = load(captures / "llama-32.jsonl")
        for row in compare(standard, peer)["runs"]:
            self.assertEqual(4, row["checks_passed"])

    def test_comparison_checks_the_request_and_reports_changed_answers(self):
        base = dict(engine="test", prompt=100, cached=0, request_sha256="a",
                    answer_sha256="b", finish="stop", output=4, first_s=2, total_s=3)
        before = [dict(base, step="4k-read", expected="512", exact=True),
                  dict(base, step="4k-review", expected=None, exact=None, cached=80)]
        longer = before + [dict(r, step=r["step"].replace("4k-", "8k-")) for r in before]
        with self.assertRaises(ValueError):
            compare(longer, before)
        self.assertEqual([], compare(longer, before, prefix=True)["changed_answers"])
        with self.assertRaises(ValueError):
            compare(longer, longer[2:], prefix=True)
        after = [before[0], dict(before[1], answer_sha256="different", output=6)]
        report = compare(before, after)
        self.assertEqual(["4k-review"], report["changed_answers"])
        self.assertEqual(5, report["runs"][1]["review_post_first_tps"])
        for change in [dict(finish="length"), dict(cached=None), dict(request_sha256="c"), dict(prompt=101)]:
            with self.assertRaises(ValueError):
                compare(before, [before[0], dict(before[1], **change)])
        with self.assertRaises(ValueError):
            compare(before, after[::-1])

    def test_paired_sessions_require_equal_prefix_reuse(self):
        captures = Path(__file__).resolve().parents[2] / "docs/benchmarks/sessions/fixed-2048"
        left = [load(captures / f"switchyard-{n}.jsonl") for n in range(1, 6)]
        right = [load(captures / f"llama-{n}.jsonl") for n in range(1, 6)]
        report = paired(left, right)
        for engine in ("switchyard", "llama.cpp"):
            self.assertEqual(4, report[engine]["medians"]["checks_passed"])
            self.assertEqual(90739, report[engine]["medians"]["cached_tokens"])
        with self.assertRaises(ValueError):
            paired(left, right[1:])
        right[0][1]["cached"] -= 1
        with self.assertRaisesRegex(ValueError, "prefix reuse"):
            paired(left, right)


if __name__ == "__main__":
    unittest.main()
