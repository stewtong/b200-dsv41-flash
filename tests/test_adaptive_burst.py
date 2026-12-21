import json
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"reproduce"))
import adaptive_burst as ab
import adaptive_score as score


class AdaptiveTest(unittest.TestCase):
    def test_single_change(self):
        original=json.loads((ROOT/"configs/1214/baseline.json").read_text())["args"]
        candidate=ab.candidate(original)
        i=original.index("--speculative-config")+1
        self.assertEqual([j for j,(x,y) in enumerate(zip(original,candidate)) if x!=y],[i])
        self.assertEqual(json.loads(candidate[i]),dict(json.loads(original[i]),
                                                      enable_adaptive_verification=True))
        with self.assertRaises(ValueError):
            ab.candidate(candidate)

    def test_pairs(self):
        cfg=json.loads((ROOT/"configs/1214/adaptive-burst.json").read_text())
        order=list(ab.schedule(cfg))
        self.assertEqual(order[0],(0,16))
        self.assertEqual(3*sum(n for r,n in order if r),915)
        self.assertEqual(len(order),26)
        for i in range(1,6):
            self.assertEqual(sorted(n for r,n in order if r==i),cfg["widths"])

    def fixture(self,n=16):
        return [dict(width=n, repeat=i, arm=arm, valid=True, steps=100 if arm!="B" else 110,
                     throughput=105 if arm=="B" else 100,visible_ms=100,completion_p95_ms=100)
                for arm in ("A0","B","A1") for i in range(1,6)]

    def test_controls(self):
        rows=self.fixture()
        self.assertTrue(score.compare(rows,16)["advance"])
        self.assertFalse(score.compare(self.fixture(32),32)["advance"])
        rows[-1]["valid"]=False
        self.assertEqual(score.compare(rows,16)["verdict"],"incomplete")
        rows=self.fixture()
        for row in rows[-3:]:
            row["throughput"]=106
        self.assertEqual(score.compare(rows,16)["verdict"],"inconclusive")
        for row in rows[-3:]:
            row["throughput"]=101
        self.assertFalse(score.compare(rows,16)["advance"])

    def test_repeatability_and_latency(self):
        rows=self.fixture()
        for r in rows[5:7]:
            r["throughput"]=100
        self.assertFalse(score.compare(rows,16)["advance"])
        rows[5]["throughput"]=106
        self.assertTrue(score.compare(rows,16)["advance"])
        for r in rows[5:8]:
            r["visible_ms"]=106
        self.assertFalse(score.compare(rows,16)["advance"])

    def test_slowest_and_timeout(self):
        rows=[dict(position=i, dispatch=1, first=1.5, end=3+i/10, finish="length",
                   tokens=2048,input=64000,cached=0,status=200,error="") for i in range(16)]
        b=dict(arm="A0",repeat=1,width=16,rows=rows)
        self.assertEqual(score.summarize(b)["completion_p95_ms"],3500)
        rows[0]["end"]=182
        result=score.summarize(b)
        self.assertAlmostEqual(result["throughput"],15*2048/180)
        self.assertFalse(result["valid"])
        self.assertIsNone(result["completion_p95_ms"])
