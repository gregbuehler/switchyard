import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from cases import cases, COUNTS, grade, canonical
from compare import load, paired, summary
from run import attempt
from recheck import select


def completion(text, finish="stop", calls=None):
    message = {"content": text}
    if calls is not None:
        message["tool_calls"] = calls
    return {"choices": [{"message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 42, "completion_tokens": 4, "prompt_tokens_details": {"cached_tokens": 7}}}


class SuiteTests(unittest.TestCase):
    def test_inventory_grows_with_unique_stratified_answers(self):
        tasks = list(cases("context"))
        self.assertEqual(64, len({c.key for c in tasks}))
        self.assertEqual([c.fingerprint() for c in tasks], [c.fingerprint() for c in cases("context")])
        previous = ""
        for j, case in enumerate(tasks):
            doc, question = case.prompt.rsplit("\n", 1)
            self.assertTrue(doc.startswith(previous))
            self.assertEqual(case.split, "context")
            previous = doc
            rows = doc.splitlines()[1:]
            i = j % 16
            matches = [(k, line.split(" | ")) for k, line in enumerate(rows) if case.answer in line]
            self.assertEqual(len(matches), 1)
            position, (device, label, slot) = matches[0]
            self.assertIn(position, range(i * len(rows) // 16, (i + 1) * len(rows) // 16))
            self.assertIn(slot if i % 2 else device, question)
            self.assertIsNone(grade(case, device if i % 2 else label))

    @classmethod
    def setUpClass(cls):
        cls.dev = list(cases("dev"))
        cls.first = {case.category: case for case in reversed(cls.dev)}

    def test_partitions(self):
        hold = list(cases("hold"))
        all_cases = self.dev + hold
        self.assertEqual((400, 100), (len(self.dev), len(hold)))
        self.assertEqual(COUNTS, Counter(c.category for c in all_cases))
        self.assertEqual(len(set(c.key for c in all_cases)), 500)
        self.assertEqual(len(set(c.prompt for c in all_cases)), 500)
        self.assertFalse({c.family for c in self.dev} & {c.family for c in hold})
        self.assertEqual([c.fingerprint() for c in cases("dev")], [c.fingerprint() for c in self.dev])

    def test_code_and_patch(self):
        code = self.first["code"]
        self.assertIsNone(grade(code, "max(-2, min(x, y+11))"))
        self.assertEqual("hidden_test", grade(code, "x"))
        for value in ("__import__('os')", "x if 1 else open('x')", "1 // 0", "1 ** 1000000", "x.real"):
            self.assertEqual("invalid_output", grade(code, value))
        patch = self.first["repair"]
        target, source = patch.files[0]
        change = dict(path=target, old=source.splitlines()[-1], new="    return (x+y+2)//3")
        self.assertIsNone(grade(patch, canonical(change)))
        self.assertEqual("patch_target", grade(patch, canonical(dict(change, path="other.py"))))
        self.assertEqual("patch_format", grade(patch, canonical(dict(change, new="    return 0\n    return 1"))))

    def test_json_and_truncation(self):
        task = self.first["structured"]
        self.assertIsNone(grade(task, canonical(task.answer)))
        self.assertTrue(grade(task, canonical(task.answer).replace("true", "1").replace("false", "0")))
        self.assertTrue(grade(task, '{"order":"x",'+canonical(task.answer)[1:]))
        row = attempt(task, "test", 4, lambda _: completion(canonical(task.answer), "length"))
        self.assertEqual("truncated", row["failure"])

    def test_recheck_only_retries_truncated_cases(self):
        rows = [dict(key=c.key, split=c.split, limit=128, failure="wrong_answer") for c in self.dev]
        rows[4]["failure"] = "truncated"
        self.assertEqual([self.dev[4]], select(rows, 512))
        with self.assertRaises(ValueError):
            select(rows[:-1], 512)
        with self.assertRaises(ValueError):
            select(rows, 128)

    def test_tool_call_and_scripted_result(self):
        case = self.first["tool"]
        call = {"id": "call1", "type": "function", "function": {
            "name": case.answer["name"], "arguments": canonical(case.answer["arguments"])}}

        def send(payload):
            if len(payload["messages"]) == 1:
                self.assertEqual(3, len(payload["tools"]))
                return completion(None, "tool_calls", [call])
            self.assertEqual(dict(role="tool", tool_call_id="call1", content=case.followup), payload["messages"][-1])
            return completion(case.final)

        row = attempt(case, "test", 128, send)
        self.assertIsNone(row["failure"])
        self.assertEqual([7, 7], [x["cached"] for x in row["turns"]])
        bad = attempt(case, "test", 128, lambda _: completion(None, "tool_calls", [call, call]))
        self.assertEqual("tool_call", bad["failure"])
        self.assertEqual(1, len(bad["turns"]))

    def test_workflow_and_comparison(self):
        case = self.first["workflow"]
        good = attempt(case, "test", 128, lambda p: completion(case.answer if len(p["messages"]) == 1 else case.final))
        bad = attempt(case, "test", 128, lambda _: completion(case.answer))
        self.assertIsNone(good["failure"])
        self.assertEqual("followup", bad["failure"])
        good.update(model="test", engine="one")
        bad.update(model="test", engine="two")
        for t in good["turns"] + bad["turns"]:
            t["seconds"] = 1
        self.assertEqual([case.key], paired([good], [bad])["lost"])
        self.assertEqual(4, summary([good, bad])["seconds_per_success"])
        self.assertEqual(16, summary([good, bad])["output_per_success"])
        bad["turns"][0]["prompt"] += 1
        self.assertEqual([case.key], paired([good], [bad])["first_prompt_counts_differ"])
        self.assertIsNone(summary([bad])["seconds_per_success"])
        with self.assertRaises(ValueError):
            paired([good], [dict(bad, fingerprint="different")])
        with TemporaryDirectory() as folder:
            path = Path(folder) / "run.jsonl"
            path.write_text(json.dumps(good))
            self.assertEqual([good], load(path))
            for row in (dict(good, family="other"), dict(good, turns=good["turns"][:1]), dict(good, limit=4)):
                path.write_text(json.dumps(row))
                with self.assertRaises(ValueError):
                    load(path)


if __name__ == "__main__":
    unittest.main()
