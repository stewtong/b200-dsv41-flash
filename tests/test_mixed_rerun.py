import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproduce"))
import mixed_rerun as rerun


class MixedRerunTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / "run"

    def simulate(self, skip_last=False, wrong_cache=False, late=False, omit_primes=False):
        def driver(args, observe):
            plan = list(rerun.mixed_load.schedule(json.loads(args.config.read_text())))
            args.out.mkdir()
            with (args.out / "requests.jsonl").open("w") as journal:
                for spec in plan:
                    def emit(kind, index, slot, length, target, start, budget):
                        cached = target if kind == "turn" and not wrong_cache else 0
                        row = dict(spec, kind=kind, index=index, slot=slot, length=length,
                                   input=length, target=target, cached=cached,
                                   dispatch=start, first=start+0.2, end=start+1, status=200,
                                   error="", finish="length", tokens=budget, budget=budget)
                        print(json.dumps(row), file=journal)

                    for j in range(spec["batch"]):
                        emit("batch", j, -1, 8192, 0, -0.5, 1024)
                        emit("batch", 36+j, -1, 8192, 0, 89.5, 1024)
                    for i, (length, target) in enumerate(spec["order"]):
                        for user in range(spec["users"]):
                            if target and not omit_primes:
                                emit("prime", 4*i+user, i, length, target, 0, 1)
                            offset = 90 if late else 10+20*i
                            emit("turn", 4*i+user, i, length, target, offset, 512)
                    if not skip_last or spec != plan[-1]:
                        observe(spec, 0, "drained")

        with patch.object(rerun.mixed_load, "run", driver):
            rerun.capture(self.folder, "unused", "model", 1)

    def test_disjoint_prompt_ranges(self):
        first, second = [rerun.config_for(i) for i in (1, 2)]
        self.assertGreater(second["prompt_seed"], first["prompt_seed"] + 8_999_999)
        self.assertEqual(first["seed"], second["seed"])
        with self.assertRaises(ValueError):
            rerun.config_for(0)

    def test_interruption_after_last_turn(self):
        with self.assertRaisesRegex(ValueError, "incomplete window"):
            self.simulate(skip_last=True)
        with self.assertRaisesRegex(ValueError, "missing completion"):
            rerun.score(self.folder)

    def test_truncated_after_completion(self):
        self.simulate()
        self.assertEqual(len(rerun.score(self.folder)), 16)
        path = self.folder / "requests.jsonl"
        path.write_bytes(path.read_bytes().splitlines(keepends=True)[0])
        with self.assertRaisesRegex(ValueError, "journal changed"):
            rerun.score(self.folder)

    def test_cache_miss_is_visible(self):
        self.simulate(wrong_cache=True)
        with self.assertRaisesRegex(ValueError, "cache count"):
            rerun.score(self.folder)

    def test_late_turn(self):
        self.simulate(late=True)
        with self.assertRaisesRegex(ValueError, "outside scored window"):
            rerun.score(self.folder)

    def test_missing_primes(self):
        self.simulate(omit_primes=True)
        with self.assertRaisesRegex(ValueError, "incomplete window"):
            rerun.score(self.folder)
