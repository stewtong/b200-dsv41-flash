"""Portable 1214 study schema, deterministic scoring and data-only replay."""
import csv
import hashlib
import io
import json
import os
import re
import tempfile
import shutil
from collections import defaultdict
from pathlib import Path
from statistics import median

REVISION = "1589ebaad349c28fa53ee02584ff0b48c1728522"
IMAGE = "vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56"
SCHEMA = "single-stream-1214/v1"
LIMIT = 1048576
# SHA-256 of canonical serve arguments. These pins also work in standalone
# copies of the replay tools. Tests derive both from the launch configuration.
CONTROL_SHA = "93a9f9cd0546cf9b04ed7cdf8097a78400eee3d579b8ffd9fbdf77653134dd3d"
RESIDENT_SHA = "60fad9170598849839894ff16e5f4b01e66dce00c4fb12095bea37729a3fbda2"
ENGRAM_PROFILES = {"A0": CONTROL_SHA, "E1": RESIDENT_SHA, "A1": CONTROL_SHA}
VARIANTS = ("A0", "E1", "E2", "G1", "G2", "S1a", "S1b", "D1", "D2", "D3", "C1", "C2", "W1", "A1")
# Input length, output budget, prefix state, parallel requests in one burst.
SCREEN = [(8000, 256, "cold", 1), (8000, 2048, "cold", 1),
          (64000, 2048, "cold", 1), (64000, 512, "warm", 1),
          (192000, 512, "warm", 1)]
FULL = SCREEN + [(256000, 2048, "cold", 1), (512000, 512, "cold", 1),
                 (512000, 512, "warm", 1)] + [
    (64000, count, cache, c) for c in (4, 8)
    for count, cache in ((2048, "cold"), (512, "warm"))]
CONTEXT = [(1024032, 128, "cold", 1), (LIMIT - 128, 128, "cold", 1),
           (8000, 32, "cold", 1)]
FIELDS = ("trial", "seed", "input", "budget", "cache", "concurrency", "repeat",
          "lane", "kind", "prompt_sha", "ids_sha", "cached", "output",
          "dispatch_ns", "first_ns", "last_ns", "end_ns", "finish", "retrieved")
INTS = set(FIELDS) - {"trial", "cache", "kind", "prompt_sha", "ids_sha", "finish"}
FILES = ("study.json", "trials.csv", "summary.json", "throughput.svg")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def is_hash(value):
    return isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{64}", value))


def read(path):
    return json.loads(path.read_bytes())


def put(path, data):
    """Publish one complete file without overwriting an earlier attempt."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
            os.link(tmp, path)
        finally:
            tmp.unlink()


def schedule(seed, mode):
    require(type(seed) is int and 0 <= seed < 2**31, "bad seed")
    require(mode in ("screen", "full"), "bad mode")
    cells = SCREEN if mode == "screen" else FULL
    for i, (n, budget, cache, width) in enumerate(CONTEXT + cells):
        kind = "retrieve" if i < 2 else "follow" if i == 2 else "fixed"
        repeats = 1 if i < 3 else 5 if mode == "screen" else 10
        for rep in range(repeats):
            yield [dict(trial=f"b{i:02}-{rep:02}-{lane}", seed=seed, input=n,
                        budget=budget, cache=cache, concurrency=width,
                        repeat=rep, lane=lane, kind=kind) for lane in range(width)]


def specs(meta):
    return [task for batch in schedule(meta["seed"], meta["mode"]) for task in batch]


def validate_profile(meta):
    if meta["source"] == "live" and meta["arm"] == "W1":
        require(meta["profile_sha"] == "10bc696a46aba9d3f065c9fac3a0d3323781b513f49a4ad9f4e75ec807a14338",
                "unexpected sliding-window profile")
    if meta["source"] == "live" and meta["arm"] in ENGRAM_PROFILES:
        require(meta["profile_sha"] == ENGRAM_PROFILES[meta["arm"]],
                "unexpected live profile for " + meta["arm"])


def validate(meta, rows):
    require(set(meta) == {"schema", "source", "arm", "seed", "mode", "revision",
                          "image", "schedule_sha", "profile_sha", "recorder_sha",
                          "qualifications", "window_sha"}, "metadata fields")
    require(meta["schema"] == SCHEMA and meta["source"] in ("fixture", "live")
            and meta["arm"] in VARIANTS and meta["revision"] == REVISION
            and meta["image"] == IMAGE, "identity mismatch")
    require(all(is_hash(meta[k]) for k in ("profile_sha", "recorder_sha", "window_sha")),
            "invalid binding")
    validate_profile(meta)
    checks = meta["qualifications"]
    require(set(checks) == {"tools", "vision", "fast", "think", "continuation",
                             "cache", "streaming", "telemetry", "context"}
            and all(type(v) is bool for v in checks.values()), "qualification fields")
    tasks = specs(meta)
    require(meta["schedule_sha"] == digest(canonical(tasks)), "schedule changed")
    validate_batch(tasks, rows)


def validate_batch(tasks, rows):
    require(len(tasks) == len(rows), "missing or surplus observations")
    for t, r in zip(tasks, rows):
        require(set(r) == set(FIELDS) and all(type(r[k]) is int for k in INTS),
                "trial field or type")
        require(all(t[k] == r[k] for k in t), "unexpected or duplicate trial")
        require(is_hash(r["ids_sha"]) and r["prompt_sha"] ==
                digest(canonical([t, r["ids_sha"]])), "input hash")
        require(0 <= r["dispatch_ns"] < r["first_ns"] <= r["last_ns"] <= r["end_ns"]
                and r["end_ns"] > r["dispatch_ns"], "stream order")
        require(r["cached"] == 0 if t["cache"] == "cold" else
                t["input"] - 1024 <= r["cached"] <= t["input"], "wrong cache state")
        require(0 < r["output"] <= t["budget"] and r["finish"] in ("stop", "length"),
                "invalid completion")
        require(r["retrieved"] == int(t["kind"] != "fixed"), "retrieval failed")
        if t["kind"] == "fixed":
            require(r["output"] == t["budget"] and r["finish"] == "length"
                    and r["last_ns"] > r["first_ns"], "incomplete fixed output")


def group(rows):
    batches = defaultdict(list)
    for row in rows:
        if row["kind"] == "fixed":
            key = (row["input"], row["budget"], row["cache"], row["concurrency"])
            batches[key, row["repeat"]].append(row)
    return batches


def summarize(rows):
    data = defaultdict(list)
    for (cell, _), batch in group(rows).items():
        n, budget, cache, width = cell
        require(min(r["dispatch_ns"] for r in batch) == 0, "burst origin")
        require(max(r["dispatch_ns"] for r in batch) < min(r["end_ns"] for r in batch),
                "requests do not overlap")
        def elapsed(r, end):
            return (r[end] - r["dispatch_ns"]) / 1e6
        data[f"{n}-{budget}-{cache}-c{width}"].append({
            "first_ms": median(elapsed(r, "first_ns") for r in batch),
            "completion_ms": median(elapsed(r, "end_ns") for r in batch),
            "decode_tps": median((budget - 1) * 1e9 / (r["last_ns"] - r["first_ns"])
                                 for r in batch),
            "output_tps": sum(r["output"] for r in batch) * 1e9 / max(r["end_ns"] for r in batch)
        })
    result = {}
    for key, samples in data.items():
        result[key] = {}
        for metric in samples[0]:
            values = [s[metric] for s in samples]
            result[key][metric] = dict(n=len(values), median=median(values),
                                       low=min(values), high=max(values), values=values)
    return result


def figure(meta, summary):
    """Deterministic vector chart using only checked labels and numbers."""
    items = sorted(summary.items())
    peak = max(cell["output_tps"]["high"] for _, cell in items)
    title = f'{meta["source"]} T-{meta["arm"]} | output tokens/s including prefill'
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="820" height="{65+len(items)*29}">',
             f'<title>{title}</title>', '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="monospace" font-size="13" fill="#173958">',
             f'<text x="10" y="20">{title}</text>',
             '<text x="10" y="40">input-output-cache-concurrency                         median [min, max]  bursts</text>']
    for i, (key, cell) in enumerate(items):
        d = cell["output_tps"]
        y = 64 + 29*i
        lines += [f'<text x="10" y="{y}">{key}</text>',
                  f'<rect x="222" y="{y-12}" width="{200*d["median"]/peak:.2f}" height="15" fill="#09726e"/>',
                  f'<text x="440" y="{y}">{d["median"]:.2f} [{d["low"]:.2f}, {d["high"]:.2f}] n={d["n"]}</text>']
    return ("\n".join(lines + ["</g></svg>"]) + "\n").encode()


def package(meta, rows):
    validate(meta, rows)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    summary = summarize(rows)
    files = {"study.json": canonical(meta), "trials.csv": buffer.getvalue().encode(),
             "summary.json": canonical(summary), "throughput.svg": figure(meta, summary)}
    files["SHA256SUMS"] = "".join(f"{digest(files[k])}  {k}\n" for k in FILES).encode()
    return files


def verify(root):
    require(not root.is_symlink() and all(p.is_file() and not p.is_symlink()
            for p in root.iterdir()), "unexpected entry")
    require({p.name for p in root.iterdir()} == set(FILES) | {"SHA256SUMS"}, "package inventory")
    meta = read(root / "study.json")
    with (root / "trials.csv").open(newline="") as f:
        rows = [{k: int(v) if k in INTS else v for k, v in row.items()} for row in csv.DictReader(f)]
    for name, data in package(meta, rows).items():
        require((root / name).read_bytes() == data, "package mismatch: " + name)
    return meta, rows


def compare(paths):
    """Require a complete paired A0 / candidate / A1. Keep screen-only work descriptive."""
    (a, ra), (b, rb), (z, rz) = [verify(p) for p in paths]
    require(a["arm"] == "A0" and z["arm"] == "A1" and b["arm"] not in ("A0", "A1")
            and a["profile_sha"] == z["profile_sha"] != b["profile_sha"], "profile mismatch")
    for key in ("source", "mode", "window_sha", "schedule_sha", "recorder_sha"):
        require(a[key] == b[key] == z[key], "unmatched " + key)
    require(a["mode"] == "full", "needs full controls")
    for x, y, w in zip(ra, rb, rz):
        for key in ("prompt_sha", "ids_sha", "cached"):
            require(x[key] == y[key] == w[key], "unmatched prompts or cached tokens")
    base, candidate, restored = map(summarize, (ra, rb, rz))
    targets = {("64000-2048-cold-c1", "output_tps"): 10,
               ("64000-2048-cold-c1", "decode_tps"): 10,
               ("64000-2048-cold-c1", "first_ms"): 15,
               ("192000-512-warm-c1", "first_ms"): 10}
    gains, drift, losses, passed = {}, [], [], []
    for cell, metrics in candidate.items():
        for metric, scores in metrics.items():
            label = cell + "/" + metric
            factors = [control[cell][metric] for control in (base, restored)]
            direction = -1 if metric.endswith("_ms") else 1
            changes = [100 * direction * (scores["median"] / ref["median"] - 1)
                       for ref in factors]
            gains[label] = dict(median_changes=changes, paired_medians=[
                median(100 * direction * (s / v - 1) for s, v in zip(scores["values"], ref["values"]))
                for ref in factors])
            target = targets.get((cell, metric))
            concurrent = not cell.endswith("-c1") and metric == "output_tps"
            if target or concurrent:
                if abs(factors[1]["median"] / factors[0]["median"] - 1) > .0500000001:
                    drift.append(label)
                if min(changes) < (-10 if concurrent else -5) - 1e-8:
                    losses.append(label)
                if target and min(changes) >= target - 1e-8:
                    passed.append(label)
    qualified = all(all(m["qualifications"].values()) for m in (a, b, z))
    outcome = ("fixture-only" if a["source"] == "fixture" else
               "inconclusive" if drift or not qualified else
               "eligible-for-review" if passed and not losses else "retain-control")
    return dict(outcome=outcome, drift=drift, regressions=losses, targets=passed,
                qualified=qualified, changes_percent_positive_better=gains)


def bundle_files(root):
    entries = {}
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), "unexpected link")
        if path.is_file() and path != root/"SHA256SUMS":
            entries[path.relative_to(root).as_posix()] = digest(path.read_bytes())
    return "".join(f"{value}  {name}\n" for name, value in entries.items()).encode()


def bundle(root, paths):
    require(all(not root.resolve().is_relative_to(p.resolve()) for p in paths),
            "bundle destination inside an arm")
    decision = compare(paths)
    root.mkdir(parents=True, mode=0o700)
    for path in paths:
        arm = verify(path)[0]["arm"]
        shutil.copytree(path, root/arm)
    put(root/"comparison.json", canonical(decision))
    put(root/"SHA256SUMS", bundle_files(root))
    return verify_bundle(root)


def verify_bundle(root):
    require(not root.is_symlink() and (root/"SHA256SUMS").read_bytes() == bundle_files(root),
            "outer inventory mismatch")
    names = {p.name for p in root.iterdir()}
    candidates = names - {"A0", "A1", "SHA256SUMS", "comparison.json"}
    require(len(names) == 5 and len(candidates) == 1 and candidates.issubset(VARIANTS),
            "expected exactly one comparison")
    paths = [root/"A0", root/candidates.pop(), root/"A1"]
    arms = [verify(p)[0] for p in paths]
    require(all(p.name == m["arm"] for p, m in zip(paths, arms)), "mislabelled profile")
    decision = compare(paths)
    require((root/"comparison.json").read_bytes() == canonical(decision), "decision mismatch")
    return dict(source=arms[0]["source"], outcome=decision["outcome"], candidate=paths[1].name)
