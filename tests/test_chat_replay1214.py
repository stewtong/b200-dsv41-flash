"""Synthetic local Chat sweeps. No inference or network access."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
TOOL = ROOT/"reproduce" if (ROOT/"reproduce").is_dir() else ROOT/"benchmarks/single-stream-1214"
sys.path.insert(0, str(TOOL))
import chat_replay1214 as chat


def fixture(full=False):
    arms = {"A0": "control", "D3": "finalist" if full else "screen"}
    if full:
        arms["A1"] = "control"
    data = dict(schema=chat.SCHEMA, source="fixture", arms={}, trials=[], inputs={})
    for a, status in arms.items():
        data["arms"][a] = dict(status=status, features=sorted(chat.FEATURES), kv=1048576)
        for row in chat.schedule(a, status != "screen"):
            n, budget, warm = row["spec"]
            count = 2 if row["prime"] else budget
            cached = n-128 if warm and not row["prime"] else 0
            values = []
            for lane in range(row["nc"]):
                start = lane/16
                prompt = hashlib.sha256(f"{row['tag']}/{lane}".encode()).hexdigest()
                values.append(dict(prompt=prompt, seed=lane, n=n, cached=cached, output=count,
                                   finish="length", done=True, ok=True, repeat_flag=False,
                                   start=start, end=start+2, total=2, e2e=count/2, first_ms=500,
                                   decode=count))
            row.update(results=values, valid=True, aggregate=count*len(values)/values[-1]["end"],
                       delta=dict(request_success_total=len(values), num_preemptions_total=0,
                                  prefix_cache_hits_total=cached*len(values)))
            data["trials"].append(row)
    for name in ["dispatch.jsonl", "events.jsonl", "trials.jsonl", *("settings-"+a for a in arms)]:
        data["inputs"][name] = "a"*64
    return data


def raw(root, data):
    root.mkdir()
    dispatch = list(chat.PILOTS)
    events = []
    for arm, info in data["arms"].items():
        (root/("settings-"+arm)).write_bytes(chat.canonical(
            dict(kv=info["kv"], limit=1048576, restarts=0, extra="discard-me")))
        events.extend(dict(stage="features", arm=arm, mode=k, ok=True) for k in info["features"])
        events.append(dict(stage="passed", arm=arm))
        if info["status"] == "control":
            events.append(dict(stage="control", arm=arm))
        else:
            scores = {k: 0 for k in [*chat.TARGETS, "warm64"]}
            events.append(dict(stage="screen", arm=arm, changes=scores))
            if info["status"] == "finalist":
                scores = dict(scores, **{f"c{w}-{s}": 0 for w in (4, 8) for s in ("cold", "warm")})
                events.append(dict(stage="finalist", arm=arm, changes=scores))
    for r in data["trials"]:
        dispatch.append((r["arm"], r["tag"], r["prime"]))
        for v in r["results"]:
            v["start"] += 4000
            v["end"] += 4000
            v["extra"] = "discard-me"
    if "A1" in data["arms"]:
        events.extend(dict(stage="skip", arm=a) for a in chat.ORDER if a not in data["arms"])
        events.append(dict(stage="timing-complete"))
    for name, rows in (("events", events), ("trials", data["trials"]),
                       ("dispatch", [dict(arm=a, tag=t, prime=p) for a, t, p in dispatch])):
        (root/(name+".jsonl")).write_bytes(b"".join(map(chat.canonical, rows)))


def cell(data, arm, spec=(64000, 2048, 0), nc=1):
    return [r for r in data["trials"] if r["arm"] == arm and tuple(r["spec"]) == spec
            and r["nc"] == nc and r["phase"] in ("time", "load") and not r["prime"]]


class ChatReplay(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        self.dest = self.root/"1214-single-stream"
        self.source = self.root/"input"

    def cli(self, *args, script="chat_replay1214.py", ok=True):
        p = subprocess.run([sys.executable, "-B", TOOL/script, *args],
                           capture_output=True, cwd=self.root)
        self.assertEqual(p.returncode == 0, ok, p.stderr)
        if ok:
            return json.loads(p.stdout)
        self.assertNotIn(b"discard-me", p.stderr)

    def test_offline_commands(self):
        raw(self.source, fixture())
        args = ("export", self.source, self.dest, "--source", "fixture")
        summary = self.cli(*args)
        self.assertEqual(summary["scored"], 355)
        self.assertEqual(summary["requests"], 526)
        self.assertEqual(summary["source"], "fixture")
        self.assertEqual(summary, self.cli("verify", self.dest))
        report = self.cli("reproduce", self.dest)
        self.assertIsNone(report["drift"])
        self.assertEqual(report["comparisons"]["D3"]["timing"], "screen-only")
        self.assertEqual(report["verdict"], "descriptive-only")
        self.assertNotIn(b"discard-me", (self.dest/"chat.json").read_bytes())
        if TOOL.name == "reproduce":
            self.assertEqual(self.cli(self.dest, script="verify_result_package.py"), summary)
        else:
            self.assertEqual(self.cli(self.dest, script="verify.py"), summary)
            self.assertEqual(self.cli(self.dest, script="reproduce.py"), report)
        self.cli(*args, ok=False)
        self.assertEqual(summary, self.cli("verify", self.dest))

    def test_inputs_and_manifest(self):
        raw(self.source, fixture(True))
        path = self.source/"manifest.json"
        path.write_bytes(chat.canonical({f.name: chat.digest(f.read_bytes()) for f in self.source.iterdir()}))
        report = chat.analyze(chat.collect(self.source, "manifest"))
        self.assertEqual(report["scored"], 990)
        self.assertEqual(report["comparisons"]["D3"]["timing"], "no-pass")
        events = self.source/"events.jsonl"
        events.write_bytes(events.read_bytes().replace(b'"decode64":0', b'"decode64":1'))
        for source in ("snapshot", "manifest"):
            self.cli("export", self.source, self.dest, "--source", source, ok=False)
            self.assertFalse(self.dest.exists())

    def test_unmatched_dispatch(self):
        raw(self.source, fixture())
        path = self.source/"dispatch.jsonl"
        path.write_bytes(path.read_bytes().split(b"\n", 1)[1])
        self.cli("export", self.source, self.dest, "--source", "snapshot", ok=False)
        self.assertFalse(self.dest.exists())

    def test_clean_pairs_drop_either_side_once(self):
        data = fixture()
        cand, base = cell(data, "D3"), cell(data, "A0")
        for row, rate in zip(cand, (1.2, .9, 1.3, .8, 1)):
            row["results"][0]["decode"] *= rate
        for row in (cand[0], base[0], base[2]):
            row["results"][0]["repeat_flag"] = True
        report = chat.analyze(data)
        d = report["comparisons"]["D3"]["screen"]["A0"]["decode64"]
        self.assertEqual((d["pairs"], d["clean_pairs"], d["excluded_repeats"]), (5, 3, [0, 2]))
        self.assertEqual(d["paired_pct"], 0)
        self.assertAlmostEqual(d["clean_pct"], -10)
        self.assertEqual(report["flagged"], 3)
        self.assertEqual(report["cell_sensitivity"]["D3"]["A0"]["64000-2048-cold-c1/decode"], d)
        for r in cand:
            r["results"][0]["repeat_flag"] = True
        d = chat.analyze(data)["comparisons"]["D3"]["screen"]["A0"]["decode64"]
        self.assertEqual(d["clean_pairs"], 0)
        self.assertIsNone(d["clean_pct"])

    def test_inclusive_first_text_target_and_control_drift(self):
        data = fixture(True)
        for candidate, closing, expected in (
                (449, 500, "timing-pass"), (450, 500, "timing-pass"), (451, 500, "no-pass"),
                (440, 524, "timing-pass"), (440, 525, "timing-pass"), (440, 526, "drift")):
            with self.subTest(candidate=candidate, closing=closing):
                for arm, value in (("D3", candidate), ("A1", closing)):
                    for row in cell(data, arm, (192000, 512, 1)):
                        row["results"][0]["first_ms"] = value
                report = chat.analyze(data)["comparisons"]["D3"]
                self.assertEqual(report["timing"], expected)

    def test_inclusive_targets_and_loss_limits(self):
        for target, threshold in chat.TARGETS.items():
            scores = {name: {"paired_pct": 0} for name in chat.TARGETS}
            scores[target]["paired_pct"] = threshold - 1e-13
            for name, limit in (("warm64", -5), ("c8-cold", -10)):
                scores[name] = {"paired_pct": limit - 1e-13}
                self.assertEqual(chat.wins(scores), [target])
                scores[name]["paired_pct"] = limit - 0.001
                self.assertEqual(chat.wins(scores), [])
                del scores[name]
            scores[target]["paired_pct"] = threshold - 0.001
            self.assertEqual(chat.wins(scores), [])

    def test_finalist_drift_and_concurrent_burst(self):
        data = fixture(True)
        for row in cell(data, "D3"):
            row["results"][0]["decode"] *= 1.3
        cell(data, "A1", nc=8)[3]["results"][6]["repeat_flag"] = True
        item = chat.analyze(data)["comparisons"]["D3"]
        self.assertEqual(item["timing"], "timing-pass")
        self.assertEqual(item["full"]["A1"]["c8-cold"]["clean_pairs"], 9)
        for row in cell(data, "A1"):
            row["results"][0]["decode"] *= 1.1
        self.assertEqual(chat.analyze(data)["comparisons"]["D3"]["timing"], "drift")
        for row in cell(data, "D3", (64000, 512, 1)):
            row["results"][0]["first_ms"] = 600
        self.assertEqual(chat.analyze(data)["comparisons"]["D3"]["timing"], "no-pass")

    def test_short_prime(self):
        data = fixture()
        next(x for x in data["trials"] if x["prime"])["results"][0].update(output=1, finish="stop")
        with self.assertRaises(ValueError):
            chat.analyze(data)

    def test_bad_schedule_and_stream(self):
        for field, wrong in (("seed", 4), ("prompt", "e"*64), ("done", False), ("ok", False),
                             ("repeat_flag", 0), ("cached", 1), ("first_ms", -1), ("output", 1),
                             ("decode", 1), ("e2e", float("nan")), ("total", 4), ("extra", "x")):
            with self.subTest(field=field):
                data = fixture()
                cell(data, "D3")[0]["results"][0][field] = wrong
                with self.assertRaises(ValueError):
                    chat.analyze(data)
        for edit in (lambda rows: rows.pop(), lambda rows: rows.insert(3, rows[2]),
                     lambda rows: rows.pop(5), lambda rows: rows[4].update(aggregate=5),
                     lambda rows: rows[1]["delta"].update(num_preemptions_total=1)):
            data = fixture()
            edit(data["trials"])
            with self.assertRaises(ValueError):
                chat.analyze(data)

    def test_rehashed_report_and_inventory(self):
        blobs = chat.package(fixture())
        self.dest.mkdir()
        for name, value in blobs.items():
            (self.dest/name).write_bytes(value)
        extra = self.dest/"extra"
        extra.write_bytes(b"")
        self.cli("verify", self.dest, ok=False)
        extra.unlink()
        (self.dest/"analysis.json").write_bytes(b"{}")
        (self.dest/"SHA256SUMS").write_bytes(blobs["SHA256SUMS"].replace(
            chat.digest(blobs["analysis.json"]).encode(), chat.digest(b"{}").encode()))
        self.cli("verify", self.dest, ok=False)


if __name__ == "__main__":
    unittest.main()
