import itertools
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reproduce"))
import placement1214 as driver
import placement_report as report
from startup1214 import read_csv


class PlacementTest(unittest.TestCase):
    def test_schedule(self):
        plan = list(driver.schedule())
        self.assertEqual(len(plan), 18)
        self.assertEqual({tuple(k for b, k, _ in plan if b == i) for i in range(1, 7)},
                         set(itertools.permutations((4, 5, 7))))
        for block in range(1, 7):
            primary = (block - 1) % 2
            assigned = {k: {i for i, t in enumerate(target) if t == primary}
                        for b, k, target in plan if b == block}
            self.assertTrue(assigned[4] < assigned[5] < assigned[7])
            for k in (4, 5, 7):
                self.assertEqual(len(assigned[k]), k)

    def test_cutoff_and_order(self):
        points = [(t, 0) for t in (2, 251, 501, 502, 995, 1011, 1550, 2100)]
        self.assertEqual(report.pattern(points, 250), "2-2-2-1-1")
        self.assertEqual(report.pattern(points, 150), "1-1-2-2-1-1")

    def test_median_of_paired_changes(self):
        data = [dict(block=b, size=size, last_ms=t + (size - 4) * b, throughput=10)
                for b, t in enumerate([100, 40, 20, 10, 30, 60], 1) for size in (4, 5, 7)]
        self.assertEqual(report.paired(data)[5]["median_delta_ms"], 3.5)
        self.assertEqual(report.paired(data)[7]["median_delta_ms"], 10.5)

    def test_reject_mismatches(self):
        root = ROOT / "results/1214-placement"
        warm, overlap = (list(read_csv(root / name)) for name in ("warmup.csv", "overlap.csv"))
        rows = list(read_csv(root / "requests.csv"))
        self.assertEqual(len(report.analyze(rows, warm, overlap)), 18)
        for key, value in [("replica", str(1 - int(rows[0]["assigned"]))),
                           ("prompt_sha256", "f"*64), ("cached", "1"),
                           ("salt_sha256", rows[2]["salt_sha256"])]:
            with self.subTest(field=key), self.assertRaises(ValueError):
                report.analyze([dict(rows[0], **{key: value})] + rows[1:], warm, overlap)
