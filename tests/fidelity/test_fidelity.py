"""The comparison must catch a regression even if the aggregate is unchanged."""
from copy import deepcopy
import unittest
from compare import compare


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        row = dict(rows=64, referencePerplexity=3.5, perplexity=3.51, meanKl=.004, deltaNll=.003,
                   p95Kl=.007, maxKl=.01, top1=.97, top5Overlap=.95, expertOverlap=.96, firstExpert=.94)
        self.report = dict(version=1, modelSha256="a"*64, captureSha256="b"*64,
                           windows={"0": row.copy(), "512": row.copy()}, overall=dict(row, rows=128))

    def test_binding(self):
        for replacement in [dict(modelSha256="f"*64), dict(captureSha256="e"*64), dict(windows={}),
                            dict(overall=dict(self.report["overall"], meanKl=float("nan")))]:
            with self.assertRaises(ValueError):
                compare(self.report, dict(self.report, **replacement), {})

    def test_deep_regression(self):
        other = deepcopy(self.report)
        other["windows"]["0"].update(meanKl=.002, top1=.99)
        other["windows"]["512"].update(meanKl=.006, top1=.95)
        result = compare(self.report, other, dict(meanKl=.001, top1=.01, expertOverlap=0))
        self.assertEqual(["512", "512"], [v["window"] for v in result["violations"]])
        self.assertEqual(0, result["change"]["overall"]["meanKl"])


if __name__ == "__main__":
    unittest.main()
