"""Test the documented offline report command against the released packages."""
import csv
import shutil
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = (ROOT / "reproduce").is_dir()
SCRIPT = ROOT / ("reproduce" if PUBLIC else "benchmarks/single-stream-1214") / "report1214.py"
RESULTS = ROOT / ("results" if PUBLIC else "benchmarks/results")
FIGURES = ROOT / "docs/1214/figures"


class TestReport(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.dest = self.folder / "report"

    def invoke(self, source, dest):
        return subprocess.run([sys.executable, "-B", SCRIPT, source, dest],
                              capture_output=True, cwd=self.folder)

    def test_report_matches_every_byte(self):
        result = self.invoke(RESULTS, self.dest)
        self.assertEqual(result.returncode, 0, result.stderr)
        expected = {"throughput.svg", "throughput.csv", "latency.svg", "latency.csv"}
        for folder in (self.dest, FIGURES):
            self.assertEqual({p.name for p in folder.iterdir()}, expected)
        for name in expected:
            fresh = self.dest / name
            self.assertEqual(fresh.read_bytes(), (FIGURES / name).read_bytes())
            if name.endswith(".svg"):
                svg = ET.parse(fresh).getroot()
                for tag in ("title", "desc"):
                    self.assertTrue(svg.findtext("{*}" + tag))
        with (self.dest / "throughput.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["stage"] for r in rows], ["C_before", "A", "C_restore"] * 2)
        self.assertEqual([r["concurrency"] for r in rows], ["1"] * 3 + ["8"] * 3)
        for row in rows:
            self.assertEqual(row["bursts"], "3")
            self.assertLess(float(row["min_output_tps"]), float(row["median_output_tps"]))
            self.assertLess(float(row["median_output_tps"]), float(row["max_output_tps"]))
        ratio = float(rows[3]["median_output_tps"]) / float(rows[4]["median_output_tps"])
        self.assertEqual(round(100 * (ratio - 1), 1), 28.1)
        with (self.dest / "latency.csv").open() as stream:
            controls = list(csv.DictReader(stream))
        self.assertEqual(len(controls), 54)
        self.assertEqual({r["arm"] for r in controls}, {"A0", "A1"})
        self.assertEqual({r["bursts"] for r in controls}, {"10"})

    def test_first_text_scales_match_medians(self):
        svg = ET.parse(FIGURES / "latency.svg")
        labels = svg.findall(".//{*}text")
        x = next(node.get("x") for node in labels if node.text == "First text (ms)")
        with (FIGURES / "latency.csv").open() as stream:
            rows = [r for r in csv.DictReader(stream) if r["metric"] == "first_ms"]
        rects = [rect for rect in svg.findall(".//{*}rect") if rect.get("x") == x]
        self.assertEqual(len(rows), 18)
        self.assertEqual(len(rects), 2 * len(rows))
        ceilings = {"cold": 13000, "warm": 150}
        for ceiling in ceilings.values():
            self.assertIn(f"0 to {ceiling:,}", [label.text for label in labels])
        for track, bar, row in zip(rects[::2], rects[1::2], rows, strict=True):
            expected = float(track.get("width")) * float(row["median"]) / ceilings[row["cache"]]
            self.assertAlmostEqual(float(bar.get("width")), expected, places=2)

    def test_refuses_overwrite_and_nested_output(self):
        self.dest.mkdir()
        keep = self.dest / "latency.svg"
        keep.write_bytes(b"keep")
        self.assertNotEqual(self.invoke(RESULTS, self.dest).returncode, 0)
        self.assertEqual(keep.read_bytes(), b"keep")
        nested = self.folder / "results"
        nested.mkdir()
        reply = self.invoke(nested, nested / "out")
        self.assertNotEqual(reply.returncode, 0)
        self.assertIn(b"output inside results", reply.stderr)
        self.assertFalse((nested / "out").exists())
        alias = self.folder / "RESULTS"
        if not alias.exists():
            alias.symlink_to(nested, target_is_directory=True)
        (nested / "study").mkdir()
        reply = self.invoke(nested, alias / "study/out")
        self.assertNotEqual(reply.returncode, 0)
        self.assertIn(b"output inside results", reply.stderr)
        self.assertFalse((nested / "study/out").exists())

    def test_missing_or_altered_input_leaves_no_report(self):
        copy = self.folder / "results"
        for study in RESULTS.glob("1214-*"):
            shutil.copytree(study, copy / study.name)
        for name in ("1214-paired-k5/fixed.csv", "1214-single-stream/ranges.csv",
                     "1214-profile-controls/controls.json", "1214-prefix-replay/comparison.json"):
            with self.subTest(file=name):
                item = copy / name
                original = item.read_bytes()
                if item.suffix == ".csv":
                    item.write_bytes(original + b"\n")
                else:
                    item.unlink()
                self.assertNotEqual(self.invoke(copy, self.dest).returncode, 0)
                self.assertFalse(self.dest.exists())
                item.write_bytes(original)
