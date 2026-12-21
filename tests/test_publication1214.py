"""Publication entry points must cover the actual live result inventories."""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reproduce"))
import launch_1214
import verify_publication as policy
import verify_result_package as results


class Publication1214(unittest.TestCase):
    def test_routed_startup(self):
        report = results.verify(ROOT / "results/1214-startup")
        self.assertEqual(len(report["bursts"]), 12)
        self.assertEqual(report["within_replica_gaps"], 36)
        self.assertEqual(report["median_gap_ms"], 586.2)
        wide = [row for row in report["bursts"] if sum(row["split"]) == 8]
        self.assertEqual([row["latest_ms"] for row in wide],
                         [2868, 3326, 3927, 2769, 4352, 3289])
        self.assertEqual(wide[-1]["order"], "10101000")
        for row in wide:
            a, b = row["split"]
            if a != b:
                self.assertEqual(row["order"][-1], "0" if a > b else "1")

    def test_approved_paths(self):
        inventory = policy.read_inventory((ROOT / policy.INVENTORY_PATH).read_bytes())
        paths = [p for p in inventory["paths"] if p.startswith("results/1214-")]
        actual = {p.relative_to(ROOT).as_posix() for d in (ROOT / "results").glob("1214-*")
                  for p in d.rglob("*") if p.is_file()}
        self.assertEqual(set(paths), actual)
        self.assertTrue(policy.check("results/1214-paired-k5/unknown.csv", b"0", inventory))
        self.assertTrue(policy.check(paths[0], b"/home/" + b"st" + b"ew/" + b"private", inventory))

    def test_core_only_is_not_a_live_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "1214-single-stream"
            shutil.copytree(ROOT / "results" / root.name / "core", root)
            with self.assertRaises(ValueError):
                results.verify(root)

    def test_mount_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "weights"
            weights.mkdir()
            alias = Path(tmp) / "alias"
            alias.symlink_to(weights, target_is_directory=True)
            for cache in (Path("/" + str(weights)), alias, alias / "nested"):
                self.assertRaises(ValueError, launch_1214.render, weights, cache, "8-79", "4,5,6,7")

    def test_render_delta(self):
        args = (Path("/example/model"), Path("/example/cache"), "8-79", "4,5,6,7")
        original = launch_1214.render(*args)
        resident = launch_1214.render(*args, resident=True)
        self.assertEqual([(a, b) for a, b in zip(original, resident, strict=True) if a != b],
                         [('{"cpu_offload":true}', '{"cpu_offload":false}')])


if __name__ == "__main__":
    unittest.main()
