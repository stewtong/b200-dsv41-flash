import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproduce"))
import adaptive_rerun as rerun


class AdaptiveRerunTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg = json.loads(rerun.CONFIG.read_text())
        self.paths = []
        for arm in ("A0", "B", "A1"):
            path = Path(tmp.name) / arm
            self.paths.append(path)
            with path.open("w") as log:
                for repeat, width in rerun.adaptive_burst.schedule(cfg):
                    first = cfg["seed"] + 100000 * repeat + 100 * width
                    rows = [dict(position=i, seed=first+i, dispatch=0, first=1,
                                 end=2, error="", status=200, finish="length",
                                 input=64000, tokens=2048, cached=0) for i in range(width)]
                    print(json.dumps(dict(arm=arm, repeat=repeat, width=width, rows=rows)), file=log)

    def test_matched(self):
        results = rerun.paired(self.paths)
        self.assertEqual([r["width"] for r in results], [1, 4, 8, 16, 32])
        self.assertTrue(all(r["verdict"] == "below threshold" for r in results))

    def test_failed_warmup(self):
        lines = self.paths[1].read_text().splitlines()
        burst = json.loads(lines[0])
        burst["rows"][0].update(status=500, error="HTTP")
        lines[0] = json.dumps(burst)
        self.paths[1].write_text("\n".join(lines))
        with self.assertRaisesRegex(ValueError, "invalid warm-up"):
            rerun.paired(self.paths)

    def test_wrong_seed(self):
        lines = self.paths[1].read_text().splitlines()
        burst = json.loads(lines[1])
        burst["rows"][0]["seed"] += 1
        lines[1] = json.dumps(burst)
        self.paths[1].write_text("\n".join(lines))
        with self.assertRaisesRegex(ValueError, "prompt mismatch"):
            rerun.paired(self.paths)

    def test_missing_or_duplicate_burst(self):
        lines = self.paths[2].read_text().splitlines()
        for altered in (lines[:-1], lines + lines[-1:]):
            self.paths[2].write_text("\n".join(altered))
            with self.assertRaises(ValueError):
                rerun.paired(self.paths)
