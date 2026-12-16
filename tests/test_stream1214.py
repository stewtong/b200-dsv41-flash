"""No hardware, network access, credentials or live deployment required."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
TOOL = HERE / "reproduce" if (HERE / "reproduce").is_dir() else HERE / "benchmarks/single-stream-1214"
sys.path.insert(0, str(TOOL))
import record1214 as rec
import replay1214 as rp


def data(arm="A0", mode="full"):
    info = rec.fixture_info("unittest", arm, mode, 1214)
    meta = rec.metadata(info, "fixture")
    rows = []
    for batch in rp.schedule(1214, mode):
        rows.extend(rec.decode(batch, [rec.simulate(t) for t in batch]))
    return meta, rows


def write_package(dest, meta, rows):
    dest.mkdir()
    for name, blob in rp.package(meta, rows).items():
        (dest/name).write_bytes(blob)


class Portable(unittest.TestCase):
    def setUp(self):
        out = tempfile.TemporaryDirectory()
        self.addCleanup(out.cleanup)
        self.base = Path(out.name)

    def test_cli_resume_and_verify(self):
        cli = "benchmark_1214.py" if TOOL.name == "reproduce" else "benchmark.py"
        def run(*args, ok=True):
            r = subprocess.run([sys.executable, "-B", TOOL/cli, *args], capture_output=True)
            self.assertEqual(r.returncode == 0, ok, r.stderr)
            return json.loads(r.stdout) if ok else None

        root, out = self.base/"private", self.base/"1214-single-stream"
        run("fixture", root, "--interrupt-after", "4", ok=False)
        first = (root/"block-000.json").read_bytes()
        run("fixture", root, "--seed", "22", ok=False)
        self.assertEqual(run("fixture", root)["trials"], 323)
        self.assertEqual((root/"block-000.json").read_bytes(), first)
        run("export", root, out)
        self.assertEqual(run("verify", out)["source"], "fixture")
        run("export", root, out, ok=False)
        self.assertEqual(len(run("reproduce", out)["summary"]), 12)
        (out/"SHA256SUMS").write_bytes(b"")
        run("verify", out, ok=False)
        (root/"block-000.json").write_bytes(b"{}")
        run("export", root, self.base/"rejected", ok=False)
        self.assertFalse((self.base/"rejected").exists())

    def test_timing_width_and_retrieval(self):
        meta, rows = data()
        rp.validate(meta, rows)
        self.assertEqual(len(rows), 323)
        self.assertEqual(rows[1]["input"]+rows[1]["budget"], rp.LIMIT)
        d = rp.summarize(rows)
        self.assertEqual(d["64000-2048-cold-c1"]["decode_tps"]["median"], 2047000)
        self.assertAlmostEqual(d["64000-2048-cold-c8"]["output_tps"]["median"], 16384/0.00327)
        self.assertEqual(d["192000-512-warm-c1"]["first_ms"]["median"], 1)
        rows[0]["retrieved"] = 0
        with self.assertRaises(ValueError):
            rp.validate(meta, rows)

    def test_bad_inputs_do_not_score(self):
        m, rows = data(mode="screen")
        self.assertEqual(len(rows), 28)
        for i, change in [(3, dict(cached=8)), (-1, dict(cached=0)), (3, dict(output=1)),
                          (4, dict(last_ns=0)), (0, dict(ids_sha="a"*64)),
                          (0, dict(private_label="x")), (3, dict(input=7))]:
            bad = list(rows)
            bad[i] = dict(rows[i], **change)
            with self.assertRaises(ValueError):
                rp.package(m, bad)
        for bad in [rows[:-1], rows + [rows[0]], [rows[1], *rows[1:]]]:
            with self.assertRaises(ValueError):
                rp.package(m, bad)
        with self.assertRaises(ValueError):
            rp.package(dict(m, image="other"), rows)

    def test_broken_streams(self):
        def packet(**d):
            return b"data: " + rp.canonical(dict(model="example", **d))
        text = packet(choices=[dict(index=0, text="answer", finish_reason=None)])
        stop = packet(choices=[dict(index=0, text="", finish_reason="length")])
        done = b"data: [DONE]"
        usage = packet(choices=[], usage=dict(prompt_tokens=8, completion_tokens=2,
                                             prompt_tokens_details=dict(cached_tokens=0)))
        for lines in [[text, stop, usage], [text, stop, done], [text, stop, usage, usage, done],
                      [stop, usage, done], [text, usage, done], [text, stop, text, usage, done]]:
            with self.assertRaises(ValueError):
                rec.extract(rec.parse_stream(lines, "example"))
        with self.assertRaises(ValueError):
            rec.parse_stream([text, stop, usage, done], "wrong")

    def test_transport_and_exact_prompt(self):
        # Exercise the real HTTP adapter with an in-memory peer. Never open a socket.
        task = next(iter(rp.schedule(1214, "full")))[0]
        with patch.object(rec.http.client, "HTTPConnection") as connection:
            response = connection.return_value.getresponse.return_value
            response.status = 200
            plain = b'{"tokens":[2,4,6]}'
            response.read.side_effect = [plain, b'{"tokens":[0,1,2,4,6,7,8]}'] + [plain]*6
            self.assertEqual(len(rec.prepare(task, "example")), task["input"])
            connection.assert_called_with("127.0.0.1", 31001, timeout=600)
            response.status = 503
            with self.assertRaises(ValueError):
                rec.post("/tokenize", {})

    def test_measure_warm_and_concurrent(self):
        batch = next(batch for batch in rp.schedule(1214, "full")
                     if batch[0]["cache"] == "warm" and len(batch) == 4)
        def peer(path, body):
            if path == "/tokenize":
                return [0, 1, 2, 3, 4] if "messages" in body else [1, 2, 3]
            self.assertEqual(path, "/v1/completions")
            self.assertEqual(len(body["prompt"]), 64000)
            now = rec.time.monotonic_ns()
            return [[now+1000000000, "text", "a"], [now+2000000000, "text", "b"],
                    [now+3000000000, "finish", "length"],
                    [now+3000000000, "usage", [64000, body["max_tokens"], 63872]],
                    [now+3100000000, "done", None]]
        with patch.object(rec, "post", side_effect=peer):
            rows = rec.decode(batch, rec.measure(batch, "example"))
        rp.validate_batch(batch, rows)
        self.assertTrue(rp.summarize(rows))

    def test_invalid_or_orphaned_attempt(self):
        info = rec.fixture_info("restart", "A0", "screen", 1)
        root = self.base/"state"
        with patch.object(rec, "simulate", side_effect=TimeoutError):
            with self.assertRaises(TimeoutError):
                rec.capture(root, info, "fixture")
        self.assertTrue((root/"failed-000.json").is_file())
        with self.assertRaises(ValueError):
            rec.capture(root, info, "fixture")
        self.assertFalse((root/"manifest.json").exists())

    def test_modified_export_with_fresh_hash(self):
        dest = self.base/"result"
        write_package(dest, *data())
        (dest/"summary.json").write_text("{}")
        (dest/"SHA256SUMS").write_text("".join(
            f"{rp.digest((dest/k).read_bytes())}  {k}\n" for k in rp.FILES))
        with self.assertRaises(ValueError):
            rp.verify(dest)

    def test_controls_and_decisions(self):
        paths = [self.base/k for k in ("A0", "E1", "A1")]
        for path in paths:
            write_package(path, *data(path.name))
        self.assertEqual(rp.compare(paths)["outcome"], "fixture-only")
        with self.assertRaises(ValueError):
            rp.compare([paths[0], paths[1], paths[0]])
        with self.assertRaises(ValueError):
            rp.compare(paths[:2])
        # Unit-level decision math only. No live-mode artifacts are emitted.
        arms = [data(path.name) for path in paths]
        for m, rows in arms:
            m.update(source="live", qualifications=dict.fromkeys(rec.CHECKS, True))
        for row in arms[1][1]:
            if row["input"] == 192000:
                row["first_ns"] = 750000
        with patch.object(rp, "verify", side_effect=arms):
            self.assertEqual(rp.compare(paths)["outcome"], "eligible-for-review")
        for row in arms[2][1]:
            if row["input"] == 192000:
                row["first_ns"] = 910000
        with patch.object(rp, "verify", side_effect=arms):
            self.assertEqual(rp.compare(paths)["outcome"], "inconclusive")


if __name__ == "__main__":
    unittest.main()
