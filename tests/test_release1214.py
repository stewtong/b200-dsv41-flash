"""Exercise complete releases, including removal of a whole, otherwise valid supplement."""
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GITHUB = (ROOT / "reproduce").is_dir()
TOOLS = ROOT / ("reproduce" if GITHUB else "benchmarks/single-stream-1214")
RESULTS = ROOT / ("results" if GITHUB else "benchmarks/results")
sys.path.insert(0, str(TOOLS))
import release1214 as release


class TestRelease1214(unittest.TestCase):
    def test_fixed_comparison_cli_requires_one_input(self):
        study = RESULTS / release.PAIRED
        src = study / "fixed.csv"
        cmd = [sys.executable, "-B", TOOLS / "fixed1214.py"]
        with tempfile.TemporaryDirectory() as tmp:
            def run(*args):
                return subprocess.run([*cmd, *args], cwd=tmp, capture_output=True)

            self.assertEqual(run("--help").returncode, 0)
            for args in ((), (src, src), ("missing.csv",)):
                with self.subTest(args=args):
                    result = run(*args)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse(result.stdout)
            result = run(src)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout, (study / "guardrails.csv").read_bytes())

    def test_missed_turn_percentiles(self):
        self.assertEqual(release.p95([1] * 18 + [math.inf] * 2), math.inf)
        self.assertEqual(release.p95([1] * 19 + [math.inf]), math.inf)
        self.assertEqual(release.p95([1] * 20 + [math.inf]), 1)
        self.assertAlmostEqual(release.p95(range(20)), 18.05)

    def test_live(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "recomputed"
            self.assertEqual(release.verify(RESULTS / release.FOCUSED, dest)["timed"], 990)
            self.assertEqual(len(release.rows(dest / "metrics.csv")), 52)
            cloned = Path(tmp) / release.FOCUSED
            shutil.copytree(RESULTS / release.FOCUSED, cloned)
            self.assertRaises(ValueError, release.verify, cloned, cloned / "out")
            self.assertFalse((cloned / "out").exists())
            stages = release.verify(RESULTS / release.PAIRED)["stages"]
            self.assertEqual([stages[a]["windows_passed"] for a in release.STAGES[:2]], [10, 13])

    def test_altered_input_or_output_even_after_resealing(self):
        for study, target in [(release.FOCUSED, "long"), (release.FOCUSED, "long/A1/rows.json"),
                              (release.FOCUSED, "profiles.json"), (release.FOCUSED, "metrics.csv"),
                              (release.PAIRED, "fixed.csv"), (release.PAIRED, "counts.json"),
                              (release.PAIRED, "extra.txt"), (release.FOCUSED, "core/A0/study.json")]:
            with self.subTest(target=target), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / study
                shutil.copytree(RESULTS / study, root)
                file = root / target
                if target == "long":
                    file.rename(Path(tmp) / "missing")
                elif target.endswith("rows.json"):
                    shutil.copyfile(root / "long/E1/rows.json", file)
                elif target.endswith("study.json"):
                    file.write_text(json.dumps(dict(json.loads(file.read_bytes()), source="fixture")))
                else:
                    file.write_bytes(b"unreviewed")
                (root / "SHA256SUMS").write_bytes(release.core.bundle_files(root))
                with self.assertRaises(ValueError):
                    release.verify(root)


if __name__ == "__main__":
    unittest.main()
