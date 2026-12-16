"""Offline replay of the fixed-output Chat Completions sweep. No model client."""
import argparse
from collections import defaultdict
from itertools import groupby
import json
import math
from pathlib import Path
from statistics import median
import sys

from replay1214 import canonical, digest, is_hash, put, require

SCHEMA = "chat-sweep-1214/v1"
ORDER = ("A0", "E1", "G1", "E2", "G2", "S1a", "S1b", "D1", "D2", "D3", "C1", "C2", "A1")
FEATURES = {"smoke", "stream", "keyed_tools", "visual_cache", "cancel"}
SCREEN = [(8000, 256, 0), (8000, 2048, 0), (64000, 2048, 0),
          (64000, 512, 1), (192000, 512, 1)]
LONG = [(256000, 2048, 0), (512000, 512, 0), (512000, 512, 1), (1024000, 128, 0)]
PILOTS = [("A0", "pilot-8000-256-0-0-1", False),
          ("A0", "pilot-64000-512-1-0-1", True), ("A0", "pilot-64000-512-1-0-1", False)]
TARGETS = {"decode64": 10, "e2e64": 10, "first64": 15, "first192": 10}
# Percentage points, matching the core comparator. Keep the recorded ratios unrounded.
PCT_TOLERANCE = 1e-8
FIELDS = "prompt seed n cached output finish done ok repeat_flag first_ms total decode e2e".split()
COUNTERS = ("request_success_total", "num_preemptions_total", "prefix_cache_hits_total")
FILES = {"chat.json", "analysis.json", "SHA256SUMS"}


def schedule(arm, full):
    """Yield the live order, including separate two-token warm primes."""
    def cells(phase, specs, i=0, width=1):
        for n, out, warm in specs:
            for prime in ([True, False] if warm else [False]):
                yield dict(arm=arm, phase=phase, spec=[n, out, warm], it=i, nc=width,
                           tag=f"{phase}-{n}-{out}-{warm}-{i}-{width}", prime=prime)

    yield from cells("qualification", [(1024128, 128, 0), (1048448, 128, 0)])
    for i in range(5):
        yield from cells("time", SCREEN, i)
    if full:
        for i in range(10):
            yield from cells("time", LONG if i < 5 else SCREEN + LONG, i)
            for width in (4, 8):
                yield from cells("load", SCREEN[2:4], i, width)
    if arm == "A0":
        yield from cells("profile", SCREEN)


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def close(x, y):
    return number(x) and math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9)


def clean(row):
    # Strip wall times, host uptime, free text, answer hashes and unneeded diagnostics.
    out = {k: row[k] for k in ("arm", "tag", "phase", "spec", "it", "nc", "prime", "valid", "aggregate")}
    out["delta"] = {k: row["delta"][k] for k in COUNTERS}
    origin = min(v["start"] for v in row["results"])
    out["results"] = [dict({k: v[k] for k in FIELDS}, start=v["start"]-origin,
                           end=v["end"]-origin) for v in row["results"]]
    return out


def check(row, expected, signatures):
    require(canonical(row) == canonical(clean(row)), "unexpected fields or burst origin")
    require(canonical({k: row[k] for k in expected}) == canonical(expected), "schedule mismatch")
    n, budget, warm = row["spec"]
    prime = row["prime"]
    fixed = not prime and row["phase"] != "qualification"
    values = row["results"]
    require(row["valid"] is True and len(values) == row["nc"], "invalid burst")
    start, end = max(v["start"] for v in values), min(v["end"] for v in values)
    require(start < end, "non-overlapping requests")
    for lane, v in enumerate(values):
        require(all(type(v[k]) is int for k in ("n", "output", "seed", "cached"))
                and 0 <= v["seed"] < 2**31 and is_hash(v["prompt"]), "invalid identity")
        require(v["ok"] is True and v["done"] is True and type(v["repeat_flag"]) is bool
                and v["n"] == n and v["finish"] in ("stop", "length")
                and 0 < v["output"] <= (2 if prime else budget), "incomplete stream")
        if prime:
            require(v["output"] == 2 and v["finish"] == "length", "incomplete warm prime")
        if fixed:
            require(v["output"] == budget and v["finish"] == "length", "short fixed output")
        hits = v["cached"]
        require(n*.95 <= hits <= n if warm and not prime else hits == 0, "cache state")
        key = row["tag"], lane
        identity = v["prompt"], v["seed"]
        require(signatures.setdefault(key, identity) == identity, "unmatched input")
        if fixed:
            require(signatures.setdefault(("hits", *key), hits) == hits, "unmatched prefix")
        require(all(number(v[k]) for k in ("start", "end", "first_ms", "total", "e2e"))
                and 0 <= v["start"] < v["end"] and 0 < v["first_ms"] <= v["total"]*1000
                and close(v["total"], v["end"]-v["start"])
                and close(v["e2e"], v["output"]/v["total"]), "request arithmetic")
        speed = v["decode"]
        if fixed or speed is not None:
            require(number(speed) and speed > 0 and v["output"] > 1
                    and (v["output"]-1)/speed <= v["total"]-v["first_ms"]/1000+1e-9,
                    "impossible decode interval")
    counters = (len(values), 0, sum(v["cached"] for v in values))
    require(all(number(row["delta"][k]) and row["delta"][k] == x
                for k, x in zip(COUNTERS, counters)), "counter mismatch")
    require(close(row["aggregate"], sum(v["output"] for v in values)/max(v["end"] for v in values)),
            "burst throughput")


def flagged(row):
    return any(v["repeat_flag"] for v in row["results"])


def metrics(row):
    n, _, warm = row["spec"]
    v = row["results"][0]
    if row["nc"] > 1:
        return {f"c{row['nc']}-{'warm' if warm else 'cold'}": row["aggregate"]}
    if n == 64000 and not warm:
        return dict(decode64=v["decode"], e2e64=v["e2e"], first64=v["first_ms"])
    if n == 192000:
        return {"first192": v["first_ms"]}
    return {"warm64": v["first_ms"]} if n == 64000 else {}


def cell_name(row):
    n, out, warm = row["spec"]
    return f"{n}-{out}-{'warm' if warm else 'cold'}-c{row['nc']}"


def cell_metrics(row):
    key = cell_name(row)
    values = {f"{key}/{k}": median(v[k] for v in row["results"])
              for k in ("first_ms", "total", "decode", "e2e")}
    values[f"{key}/burst_tps"] = row["aggregate"]
    return values


def paired(rows, control, full, extract=metrics):
    pairs = defaultdict(list)
    for tag, row in rows.items():
        if not full and (row["it"] >= 5 or tuple(row["spec"]) not in SCREEN or row["nc"] != 1):
            continue
        ref = control[tag]
        base = extract(ref)
        for name, value in extract(row).items():
            latency = name.startswith(("first", "warm")) or name.endswith(("/first_ms", "/total"))
            sign = -100 if latency else 100
            pairs[name].append(((value/base[name]-1)*sign, flagged(row) or flagged(ref), row["it"]))
    report = {}
    for name, observations in pairs.items():
        kept = [x for x, drop, _ in observations if not drop]
        report[name] = dict(pairs=len(observations), paired_pct=median(x for x, _, _ in observations),
                            clean_pairs=len(kept), clean_pct=median(kept) if kept else None,
                            excluded_repeats=sorted(i for _, drop, i in observations if drop))
    return report


def wins(scores):
    if any(s["paired_pct"] < (-10 if name.startswith("c") else -5) - PCT_TOLERANCE
           for name, s in scores.items()):
        return []
    return sorted(name for name, threshold in TARGETS.items()
                  if scores[name]["paired_pct"] >= threshold - PCT_TOLERANCE)


def summarize(rows):
    groups = defaultdict(list)
    for row in rows.values():
        groups[cell_name(row)].append(row)
    result = {}
    for cell, bursts in groups.items():
        values = [v for row in bursts for v in row["results"]]
        result[cell] = dict(requests=len(values), bursts=len(bursts),
                            flagged=sum(v["repeat_flag"] for v in values),
                            medians={k: median(v[k] for v in values)
                                     for k in ("first_ms", "decode", "total", "e2e", "cached")},
                            median_burst_tps=median(r["aggregate"] for r in bursts))
    return result

def analyze(data):
    require(set(data) == {"schema", "source", "inputs", "trials", "arms"}
            and data["schema"] == SCHEMA and data["source"] in ("snapshot", "manifest", "fixture"),
            "unknown study")
    arms = data["arms"]
    require("A0" in arms and set(arms) <= set(ORDER), "unknown arm")
    measured = []
    for arm in ORDER:
        if arm not in arms:
            continue
        info = arms[arm]
        status = info["status"]
        if status in ("skip", "defer", "variant-failure", "startup-failure"):
            require(arm not in ("A0", "A1") and set(info) == {"status"}, "invalid disposition")
            continue
        require(set(info) == {"status", "kv", "features"} and type(info["kv"]) is int
                and info["kv"] >= 1048576 and info["features"] == sorted(FEATURES), "qualification")
        require(status == "control" if arm in ("A0", "A1") else status in ("screen", "finalist"),
                "invalid arm class")
        measured.append(arm)
    files = {"events.jsonl", "trials.jsonl", "dispatch.jsonl"} | {"settings-"+a for a in measured}
    require(set(data["inputs"]) == files and all(is_hash(h) for h in data["inputs"].values()),
            "missing input digest")
    if data["source"] == "manifest":
        require(set(arms) == set(ORDER), "unfinished window")
    tables, signatures, by_arm = {}, {}, {}
    for arm, block in groupby(data["trials"], key=lambda r: r["arm"]):
        require(arm in measured and arm not in tables, "unexpected arm")
        rows = tables[arm] = {}
        full = arms[arm]["status"] != "screen"
        for row, expected in zip(block, schedule(arm, full), strict=True):
            check(row, expected, signatures)
            if not row["prime"] and row["phase"] in ("time", "load"):
                rows[row["tag"]] = row
        by_arm[arm] = summarize(rows)
    require(list(tables) == measured, "missing or reordered arm")
    controls = [a for a in ("A0", "A1") if a in tables]
    drift = paired(tables["A1"], tables["A0"], True) if "A1" in tables else None
    results = {}
    for arm in measured:
        if arm in controls:
            continue
        screens = {a: paired(tables[arm], tables[a], False) for a in controls}
        item = results[arm] = dict(screen=screens, screen_targets=wins(screens["A0"]),
                                   timing="screen-only")
        if arms[arm]["status"] == "finalist":
            full = item["full"] = {a: paired(tables[arm], tables[a], True) for a in controls}
            item["timing"] = "missing-control"
            if drift is not None:
                both = set(wins(full["A0"])) & set(wins(full["A1"]))
                stable = sorted(k for k in both if abs(drift[k]["paired_pct"]) <= 5 + PCT_TOLERANCE)
                item.update(stable=stable, timing="timing-pass" if stable else "drift" if both else "no-pass")
    sensitivity = {arm: {a: paired(rows, tables[a], True, cell_metrics)
                         for a in controls if a != arm}
                   for arm, rows in tables.items() if arm != "A0"}
    cells = [cell for group in by_arm.values() for cell in group.values()]
    return dict(schema=SCHEMA, source=data["source"], verdict="descriptive-only",
                requests=sum(len(r["results"]) for r in data["trials"]),
                scored=sum(c["requests"] for c in cells), flagged=sum(c["flagged"] for c in cells),
                arms=arms, cells=by_arm, comparisons=results, drift=drift,
                cell_sensitivity=sensitivity)


def parse(blob):
    def unique(pairs):
        obj = dict(pairs)
        require(len(obj) == len(pairs), "duplicate field")
        return obj
    return json.loads(blob, object_pairs_hook=unique)


def collect(root, source):
    """Read a private copy only. Bind each consumed file to its bytes."""
    hashes = {}

    def load(name):
        path = root/name
        require(path.is_file() and not path.is_symlink(), "missing source")
        blob = path.read_bytes()
        hashes[name] = digest(blob)
        if name.endswith(".jsonl"):
            return [parse(line) for line in blob.splitlines()]
        return parse(blob)

    trials = load("trials.jsonl")
    dispatch = [(d["arm"], d["tag"], d["prime"]) for d in load("dispatch.jsonl")]
    expected = PILOTS + [(r["arm"], r["tag"], r["prime"]) for r in trials]
    require(canonical(dispatch) == canonical(expected), "dispatch mismatch")
    events = load("events.jsonl")
    arms, reports = {}, {}
    for event in events:
        stage = event["stage"]
        if stage not in ("screen", "finalist", "control", "variant-failure", "skip", "defer"):
            continue
        a = event["arm"]
        require(a in ORDER, "unknown arm")
        if stage == "finalist":
            require(arms[a]["status"] == "screen", "missing screen")
            arms[a]["status"] = stage
        else:
            require(a not in arms, "duplicate disposition")
            if stage == "variant-failure" and event.get("reason") == "startup":
                stage = "startup-failure"
            arms[a] = dict(status=stage)
        if stage in ("control", "screen"):
            info = load("settings-"+a)
            require(info["limit"] == 1048576 and info["restarts"] == 0, "context or restart")
            features = [e for e in events if e["stage"] == "features" and e["arm"] == a]
            require(all(e["ok"] is True for e in features)
                    and any(e["stage"] == "passed" and e["arm"] == a for e in events), "feature failure")
            arms[a].update(kv=info["kv"], features=sorted({e["mode"] for e in features}))
        if stage in ("screen", "finalist"):
            reports[a, stage] = event["changes"]
    if source == "manifest":
        manifest = load("manifest.json")
        hashes.pop("manifest.json")
        require(all(manifest[name] == h for name, h in hashes.items())
                and any(e["stage"] == "timing-complete" for e in events), "unsealed timing")
    data = dict(schema=SCHEMA, source=source, inputs=hashes, arms=arms,
                trials=[clean(row) for row in trials])
    summary = analyze(data)
    for (arm, stage), logged in reports.items():
        metrics = summary["comparisons"][arm]["screen" if stage == "screen" else "full"]["A0"]
        require(set(logged) == set(metrics)
                and all(close(logged[k], v["paired_pct"]) for k, v in metrics.items()), "score mismatch")
    return data


def package(data):
    blobs = {"chat.json": canonical(data), "analysis.json": canonical(analyze(data))}
    blobs["SHA256SUMS"] = "".join(f"{digest(blobs[k])}  {k}\n" for k in sorted(blobs)).encode()
    return blobs


def verify(root):
    require(not root.is_symlink() and {p.name for p in root.iterdir()} == FILES
            and all(p.is_file() and not p.is_symlink() for p in root.iterdir()), "package inventory")
    blobs = package(parse((root/"chat.json").read_bytes()))
    require(all((root/k).read_bytes() == blob for k, blob in blobs.items()), "package mismatch")
    return parse(blobs["analysis.json"])


def brief(report):
    return {k: report[k] for k in ("schema", "source", "verdict", "requests", "scored", "flagged")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    export = sub.add_parser("export")
    export.add_argument("root", type=Path)
    export.add_argument("dest", type=Path)
    export.add_argument("--source", choices=("snapshot", "manifest", "fixture"), required=True)
    for command in ("verify", "reproduce"):
        sub.add_parser(command).add_argument("root", type=Path)
    args = parser.parse_args(argv)
    try:
        root = args.root
        if args.action == "export":
            require(not args.dest.resolve().is_relative_to(root.resolve()), "keep source separate")
            blobs = package(collect(root, args.source))
            root = args.dest
            root.mkdir(mode=0o700)
            for name, blob in blobs.items():
                put(root/name, blob)
        report = verify(root)
        print(canonical(report if args.action == "reproduce" else brief(report)).decode(), end="")
    except (ValueError, TypeError, KeyError, OSError, IndexError, ArithmeticError, AttributeError) as exc:
        print(f"Chat replay failed ({type(exc).__name__})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
