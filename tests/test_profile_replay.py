"""Exercise the reviewed aggregate packages through both command line entry points."""

import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_LAYOUT = (ROOT / "benchmarks/single-stream-1214").is_dir()
TOOLS = ROOT / ("benchmarks/single-stream-1214" if PRIVATE_LAYOUT else "reproduce")
DATA = ROOT / ("benchmarks/results" if PRIVATE_LAYOUT else "results")
sys.path.insert(0, str(TOOLS))
import profile_controls1214 as controls
import replay1214 as rp
import render_replay1214 as renderer
import million1214 as million
import profile_report1214 as report
import replay_window1214 as trial
import trace_summary1214 as trace
from profile_pins1214 import PINS, verify


class ProfileTests(unittest.TestCase):
    def test_cold_only_win_does_not_support_warm_replay(self):
        # Exercise scoring in memory. Do not emit a candidate package.
        from unittest.mock import patch

        path = DATA / "1214-profile-controls"
        original, rows = rp.verify(path / "core/A0")
        long_rows = rp.read(path / "long/A0/rows.json")
        manifests = {arm: rp.digest(arm.encode()) for arm in trial.ARMS}

        def synthetic(core):
            meta = dict(original, arm=core.name)
            events = copy.deepcopy(rows)
            if core.name == "W1":
                meta["profile_sha"] = (
                    "10bc696a46aba9d3f065c9fac3a0d3323781b513f49a4ad9f4e75ec807a14338"
                )
                for row in events:
                    if row["input"] == 64000 and row["cache"] == "cold" and row["concurrency"] == 1:
                        for key in ("last_ns", "end_ns"):
                            row[key] = (row[key] + row["first_ns"]) // 2
            return meta, events

        with (
            patch.object(rp, "verify", side_effect=synthetic),
            patch.object(million, "verify", return_value=long_rows),
        ):
            result = trial.compare(path, manifests)
        self.assertEqual(result["outcome"], "eligible-for-review")
        self.assertIn("64000-2048-cold-c1/decode_tps", result["targets"])
        self.assertNotIn(trial.SHORT, result["targets"])
        self.assertFalse(result["warm_target_met"])

    def test_pilot(self):
        from unittest.mock import patch
        import pilot1214 as pilot

        path = TOOLS / "pilot1214.py"
        cmd = [sys.executable, "-EsB", path, "--seed", "1214"]
        self.assertEqual(subprocess.run(cmd, capture_output=True).returncode, 2)
        data = json.loads(subprocess.check_output([*cmd, "--fixture"]))
        self.assertEqual(data["inputs"], [1024032, 1048448, 8000, 1024000])
        self.assertEqual(data["source"], "fixture")
        self.assertFalse(data["scored"])
        with (
            patch.object(pilot.rec, "framing", return_value=([1, 2], [3, 4])),
            patch.object(
                pilot.rec, "measure", side_effect=lambda b, _: [pilot.rec.simulate(b[0])]
            ) as core,
            patch.object(
                million, "request", side_effect=lambda t, _: pilot.rec.simulate(t)
            ) as extra,
            patch.object(pilot.rec, "post", side_effect=AssertionError("network")),
        ):
            self.assertEqual(pilot.pilot(1214, "/model")["outputs"], data["outputs"])
            self.assertEqual((core.call_count, extra.call_count), (3, 1))
            extra.side_effect = None
            bad = pilot.rec.simulate(million.schedule(1214)[0])
            bad["events"][0][2] = "wrong"
            extra.return_value = bad
            self.assertRaises(ValueError, pilot.pilot, 1214, "/model")

    def test_render(self):
        cmd = renderer.render(Path("/example/weights"), Path("/example/cache"), "0-23", "4,5,6,7")
        args = cmd[cmd.index(rp.IMAGE) + 1 :]
        self.assertEqual(args[-1], "--no-swa-bounded-replay")
        self.assertEqual(rp.digest(rp.canonical(args[:-1])), rp.CONTROL_SHA)
        self.assertIn("127.0.0.1:31001:8000", cmd)
        self.assertRaises(ValueError, renderer.variant, cmd)
        self.assertRaises(ValueError, renderer.variant, cmd[:-2])
        if PRIVATE_LAYOUT:
            self.assertIn("dsv41-1214-w1-1", cmd)
            self.assertNotIn("dsv41-1214-c-1", cmd)

    def test_cli(self):
        for key, script in (
            ("1214-profile-controls", "profile_controls1214.py"),
            ("1214-prefix-replay", "replay_window1214.py"),
        ):
            path = DATA / key
            expected = verify(path)
            args = [sys.executable, "-EsB", TOOLS / script, path, "--sha256"]
            self.assertEqual(json.loads(subprocess.check_output([*args, PINS[key]])), expected)
            bad = subprocess.run([*args, "0" * 64], capture_output=True)
            self.assertEqual(bad.returncode, 2)
        self.assertRaises(ValueError, verify, DATA / "unknown")

    def test_schedule_and_trace_coverage(self):
        path = DATA / "1214-profile-controls"
        data = rp.read(path / "diagnostics.json")
        rows = data["observations"]
        self.assertEqual(trace.summarize(rows), data["summary"])
        self.assertEqual(sum(s["warning_reports"] for s in data["summary"].values()), 16)
        self.assertEqual(sum(r.get("classification") == "unclassified" for r in rows), 8)
        self.assertRaises(ValueError, trace.summarize, rows[:-1])
        for key, value in (
            ("cached", 0),
            ("classification", "correlated"),
            ("unexpected", "example"),
            ("end_ns", 0),
            ("union_ns", {"other": 1}),
        ):
            changed = copy.deepcopy(rows)
            changed[11][key] = value
            self.assertRaises(ValueError, trace.summarize, changed)
        bad = copy.deepcopy(rows)
        bad[6]["steps"][0]["padded"] = 64000
        self.assertRaises(ValueError, trace.summarize, bad)

    def test_decode_counts_must_support_reported_output(self):
        data = rp.read(DATA / "1214-profile-controls" / "diagnostics.json")
        for row in data["observations"]:
            for group in row.get("steps", []):
                if group["phase"] == "verify":
                    group["accepted"] = 0
        with self.assertRaisesRegex(ValueError, "insufficient decode tokens"):
            trace.summarize(data["observations"])

    def test_integrity(self):
        for name, decoder, filename in (
            ("1214-profile-controls", controls, "controls.json"),
            ("1214-prefix-replay", trial, "comparison.json"),
        ):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp) / name
                shutil.copytree(DATA / name, root)
                path = root / filename
                original = path.read_bytes()
                result = json.loads(original)
                result["outcome"] = "unexpected"
                path.write_bytes(rp.canonical(result))
                self.assertRaises(ValueError, verify, root)
                sums = root / "SHA256SUMS"
                sums.write_bytes(rp.bundle_files(root))
                self.assertRaises(ValueError, verify, root)
                self.assertRaises(ValueError, decoder.verify, root, rp.digest(sums.read_bytes()))
                path.write_bytes(original)
                extra = root / "unexpected.csv"
                extra.write_bytes(b"1")
                sums.write_bytes(rp.bundle_files(root))
                self.assertRaises(ValueError, decoder.verify, root, rp.digest(sums.read_bytes()))

    def test_regeneration(self):
        files = report.build(DATA)
        self.assertEqual(
            set(files), {"capture-timings.csv", "decision-metrics.csv", "controls.svg", "prefix-replay.svg"}
        )
        for name, data in files.items():
            self.assertEqual((ROOT / "docs/replay-1214" / name).read_bytes(), data.encode())

    def test_archived_rows(self):
        seen = {}
        for name, arms in (
            ("1214-profile-controls", controls.ARMS),
            ("1214-prefix-replay", trial.ARMS),
        ):
            root = DATA / name
            for arm in arms:
                data = rp.read(root / "long" / arm / "rows.json")
                label = rp.digest(rp.canonical(data))
                seen[label] = data["binding"]["generator"]
                meta = rp.read(root / "core" / arm / "study.json")
                self.assertIn("summary.json", million.package(meta, data))
                # A new digest cannot inherit an older producer's exception.
                data["rows"][0]["end_ns"] += 1
                self.assertRaisesRegex(
                    ValueError, "supplement binding", million.package, meta, data
                )
        self.assertEqual(seen, million.PROFILE_ARCHIVE)
        self.assertEqual(len(seen), 5)
        self.assertEqual(len(set(seen.values())), 2)

    def test_candidate_pin(self):
        rp.validate_profile(
            dict(
                source="live",
                arm="W1",
                profile_sha="10bc696a46aba9d3f065c9fac3a0d3323781b513f49a4ad9f4e75ec807a14338",
            )
        )
        for pin in (rp.CONTROL_SHA, rp.RESIDENT_SHA):
            self.assertRaises(
                ValueError, rp.validate_profile, dict(source="live", arm="W1", profile_sha=pin)
            )

    def test_window_verdict_and_coverage(self):
        path = DATA / "1214-prefix-replay"
        result = verify(path)
        self.assertTrue(result["qualified"])
        self.assertEqual(result["observations"], 999)
        self.assertEqual(result["scheduled_primes"], 450)
        self.assertEqual(result["targets"], [])
        self.assertFalse(result["warm_target_met"])
        self.assertIn("192000-512-warm-c1/first_ms", result["drift"])
        self.assertEqual(result["outcome"], "inconclusive")
        manifests = rp.read(path / "manifests.json")
        manifests["E1"] = manifests.pop("W1")
        self.assertRaises(ValueError, trial.compare, path, manifests)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / path.name
            shutil.copytree(path, root)
            (root / "long/W1/rows.json").unlink()
            self.assertRaises(ValueError, verify, root)
        self.assertRaises(ValueError, trial.compare, DATA / "1214-prefix-replay", {})


if __name__ == "__main__":
    unittest.main()
