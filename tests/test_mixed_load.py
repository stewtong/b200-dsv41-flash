import io
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'reproduce'))
import mixed_load as ml
import mixed_score as ms


class MixedTest(unittest.TestCase):
    def test_balance(self):
        cfg = json.loads((ROOT/'configs/1214/mixed-load.json').read_text())
        runs = list(ml.schedule(cfg))
        self.assertEqual(len(runs), 40)
        self.assertEqual(sum(r["users"]*4 for r in runs), 320)
        for j in range(4):
            for c in cfg["conditions"]:
                self.assertEqual(sum(r["order"][j] == c for r in runs[::5]), 2)
        for i in range(0, 40, 5):
            block = runs[i:i+5]
            self.assertEqual(sorted([r["batch"], r["users"]] for r in block), cfg["windows"])
            self.assertTrue(all(r["order"] == block[0]["order"] for r in block))

    def test_prime_boundary(self):
        for length, target in ((8192, 7168), (65536, 57344)):
            a, b = [ml.body_for("example", (4,21), 42, length, 1, "x", target, p)
                    ["messages"][0]["content"].splitlines()[0].split()[1:] for p in (True,False)]
            self.assertEqual(len(a), length-21)
            self.assertEqual(a[:target-4], b[:target-4])
            self.assertNotEqual(a[target-4], b[target-4])

    def test_window_rotation(self):
        words = [ml.body_for("example", (4,21), 42, 8192, 1, "x", rotation=w)
                 ["messages"][0]["content"].split() for w in range(1,6)]
        self.assertEqual(len({w[1] for w in words}), 5)
        self.assertTrue(all(w[2:] == words[0][2:] for w in words))

    def test_content_and_unknown_cache(self):
        data = (b'data: {"choices":[{"delta":{"reasoning_content":"x"}}]}\n'
                b'data: {"choices":[{"delta":{"content":""}}]}\n'
                b'data: {"choices":[{"delta":{"content":"abc"},"finish_reason":"length"}]}\n'
                b'data: {"usage":{"prompt_tokens":8192,"completion_tokens":1}}\n'
                b'data: [DONE]\n')
        row = {}
        ml.cb.consume(io.BytesIO(data), row, iter(range(5)).__next__)
        self.assertEqual(row["first"], 2)
        self.assertIsNone(row["cached"])

    def job(self, dispatch, end, tokens=10):
        return dict(kind="batch", block=1, users=0, batch=36, error="", status=200,
                    finish="length", tokens=tokens, dispatch=dispatch, end=end)

    def test_boundary(self):
        jobs = [self.job(-1, 0), self.job(1, 15), self.job(50, 90),
                dict(self.job(5, 12), error="EOFError")]
        result = ms.batch_stats(jobs)
        self.assertEqual((result["start"], result["end"], result["late"]), (1, 1, 1))
        self.assertEqual(result["rate"], 20/90)
        self.assertEqual((result["floor"],result["ceil"]), (10/90,30/90))

    def test_pairing(self):
        rows = [self.job(1, 10, 100), dict(self.job(1, 10, 90), users=1)]
        for load in (0, 36):
            for (length, target), extra in zip(ms.CONDITIONS, (20,10,60,15)):
                rows.append(dict(self.job(0, 1), batch=load, users=1, kind="turn",
                                 first=(100+(extra if load else 0))/1000,
                                 length=length, input=length, target=target, cached=target))
        r = ms.score(rows)[0]
        self.assertAlmostEqual(r["H1"], 40)
        self.assertAlmostEqual(r["H2_long"], 45)
        self.assertAlmostEqual(r["H3"], 16.25)
        self.assertAlmostEqual(r["same_uncached"], -5)
        rows[-1]["cached"] = 0
        self.assertNotIn("same_uncached", ms.score(rows)[0])
        self.assertAlmostEqual(ms.score(rows)[0]["H2_long"], 45)
        rows[-1]["error"] = "EOFError"
        self.assertNotIn("H3", ms.score(rows)[0])
        self.assertNotIn("H2_long", ms.score(rows)[0])
