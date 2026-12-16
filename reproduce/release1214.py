"""Recount the frozen K5 and Engram studies using only portable tables."""
import argparse
import csv
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

import fixed1214
import million1214
import replay1214 as core
from replay1214 import canonical, digest, read, require

ARMS = ("A0", "E1", "A1")
STAGES = ("A", "C_before", "C_restore")
PAIRED = "1214-paired-k5"
FOCUSED = "1214-single-stream"
# These pins bind the measured inputs independently of each package's own checksum file.
PINS = {
    "1214-paired-k5": "6e04d80fdb8d31bc48455947287a53ac274da4aa0abc2de2b57d7834954a44a9",
    "1214-single-stream": "38f07defffbeca49fb91f9ecb23b80599caebb52d514e849e15a7225ab94912a",
}


def csv_bytes(rows):
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    return buf.getvalue().encode()


def rows(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def equal(x, y):
    require(math.isclose(float(x), float(y), rel_tol=1e-10, abs_tol=1e-10),
            f"recount mismatch {x} vs {y}")


def p95(values):
    values = sorted(values)
    rank = .95 * (len(values) - 1)
    i = math.floor(rank)
    # Missed turns have infinite latency. Avoid subtracting infinity from itself.
    if rank == i or values[i] == values[i + 1]:
        return values[i]
    return values[i] + (values[i + 1] - values[i]) * (rank - i)


def capacity(group, record):
    sample = [r for r in group if record["engine"] in (r["replica"], "pooled")]
    good = [r for r in sample if r["ok"] == "True"]
    require(len(sample) == int(record["scheduled"]) and len(good) == int(record["completed"]),
            "capacity coverage")
    for field, metric in [("first", "first_p95_s"), ("end", "completion_p95_s")]:
        latencies = [float(r[field]) - float(r["dispatch"]) if r[field] else math.inf
                     for r in sample]
        equal(p95(latencies), record[metric])
    for key, field in [("quality_flags", "flag"), ("capped", "capped"),
                       ("overload_count", "overload")]:
        equal(record[key], sum(r[field] == "True" for r in sample))
    equal(record["undrained_count"], sum(r["drain_ok"] == "False" for r in sample))
    tokens = sum(int(r["tokens"]) for r in good)
    equal(tokens, record["tokens"])
    equal(tokens / 360, record["offered_tps"])
    equal(tokens / max(360, max(float(r["end"]) for r in good) - 60),
          record["delivered_tps"])
    passed = (len(good) == len(sample) and float(record["first_p95_s"]) <= 10
              and float(record["completion_p95_s"]) <= 30
              and not int(record["overload_count"]) and not int(record["undrained_count"]))
    require(str(passed) == record["pass"], "capacity outcome")
    return passed


def mixed(group, record):
    sample = [r for r in group if record["mode"] in ("all", r["mode"])]
    equal(record["scheduled"], len(sample))
    for origin in ("scheduled", "dispatch"):
        for limit in (1, 5):
            count = sum(r["ok"] == r["correct"] == "True" and bool(r[origin])
                        and 0 <= float(r["scheduled"]) < 60
                        and float(r["scheduled"]) <= float(r["end"]) <= 60
                        and 0 <= float(r["end"]) - float(r[origin]) <= limit
                        for r in sample)
            prefix = f"{origin}_{limit}s_"
            equal(count / 60, record[prefix + "tasks_per_s"])
            equal(len(sample) - count, record[prefix + "missed"])


def paired(root):
    groups = defaultdict(list)
    for r in rows(root / "observations.csv"):
        group = groups[r["stage"], r["order"]]
        equal(len(group), r["position"])
        group.append(r)
    schedule = rows(root / "coverage.csv")
    require(len(schedule) == len(groups) == 120, "schedule")
    by_case = {}
    excluded = set()
    for row in schedule:
        stage, order = row["stage"], row["order"]
        key = (stage, row["panel"], row["case"], row["repeat"])
        sample = groups[stage, order]
        require(key not in by_case and len(sample) == int(row["planned"]), "missing block")
        by_case[key] = sample
        good = [r for r in sample if r["ok"] == "True"]
        equal(row["completed"], len(good))
        equal(row["sent"], sum(bool(r["dispatch"]) for r in sample))
        equal(row["output_tokens"], sum(int(r["tokens"]) for r in good))
        equal(row["correct"], sum(r["correct"] == "True" for r in good))
        equal(row["cached_tokens"], sum(int(r["cached"] or 0) for r in sample))
        if row["panel"] in ("fixed", "natural") and int(row["cached_tokens"]):
            excluded.add((row["panel"], row["case"], row["repeat"]))
    require(len(excluded) == 4, "cold exclusions")
    fixed = rows(root / "fixed.csv")
    require(len(fixed) == 144, "fixed grid")
    for r in fixed:
        sample = by_case[r["stage"], "fixed", r["case"], r["repeat"]]
        require(all(x["tokens"] == "2048" and x["ok"] == "True" for x in sample),
                "fixed length")
        require((r["usable"] == "yes") == all(x["cached"] == "0" for x in sample),
                "cold flag")
        values = {
            "first_median_s": median(float(x["first"]) - float(x["dispatch"]) for x in sample),
            "completion_median_s": median(float(x["end"]) - float(x["dispatch"]) for x in sample),
            "decode_ms_per_token_median": median(
                (float(x["last"]) - float(x["first"])) * 1000 / 2047 for x in sample),
            "verified_tokens_per_s": len(sample) * 2048 / (
                max(float(x["end"]) for x in sample) - min(float(x["dispatch"]) for x in sample))
        }
        equal(r["value"], values[r["metric"]])
    buf = io.StringIO()
    fixed1214.write(fixed, buf)
    require(buf.getvalue().encode() == (root / "guardrails.csv").read_bytes(), "fixed ratios")
    series = defaultdict(list)
    for r in fixed:
        if ("fixed", r["case"], r["repeat"]) not in excluded:
            series["fixed", r["case"], r["metric"], r["stage"]].append(float(r["value"]))
    for (stage, panel, case, rep), sample in by_case.items():
        if (panel, case, rep) in excluded:
            continue
        if panel == "interactive":
            require(len(sample) == 6 and all(x["correct"] == "True" for x in sample),
                    "interactive answers")
            first = [float(x["first"]) - float(x["dispatch"]) for x in sample]
            series[panel, case, "cold_first_s", stage].append(first[0])
            series[panel, case, "warm_first_s", stage].append(median(first[1:]))
        if panel == "natural":
            duration = max(float(x["end"]) for x in sample) - min(float(x["dispatch"]) for x in sample)
            series[panel, case, "output_tps", stage].append(sum(int(x["tokens"]) for x in sample) / duration)
            series[panel, case, "accuracy", stage].append(
                sum(x["correct"] == "True" for x in sample) / len(sample))
            for field in ("first", "end"):
                series[panel, case, field + "_s", stage].append(
                    median(float(x[field]) - float(x["dispatch"]) for x in sample))
    for r in rows(root / "mixed.csv"):
        mixed(by_case[r["stage"], "mixed", r["case"], r["repeat"]], r)
        for name in r:
            if name.endswith("tasks_per_s"):
                series["mixed", r["case"] + "-" + r["mode"], name, r["stage"]].append(float(r[name]))
    report = [["panel", "case", "metric", "stage", "n", "min", "median", "max"]]
    for key, vals in sorted(series.items()):
        report.append([*key, len(vals), min(vals), median(vals), max(vals)])
    windows = defaultdict(list)
    pooled = {}
    for record in rows(root / "capacity.csv"):
        key = (record["stage"], record["order"])
        passed = capacity(groups[key], record)
        if record["engine"] == "pooled":
            pooled[key] = record
        else:
            windows[key].append(passed)
    totals = {}
    channels = rows(root / "channels.csv")
    for stage in STAGES[:2]:
        selected = [r for r in channels if r["stage"] == stage]
        require(len(selected) == 14, "window count")
        for row in selected:
            record = pooled[stage, row["order"]]
            equal(record["quality_flags"], int(row["visible"]) + int(row["reasoning_only"]))
        totals[stage] = {k: sum(int(r[k]) for (s, _), r in pooled.items() if s == stage)
                         for k in ("scheduled", "completed", "quality_flags", "capped")}
        totals[stage].update({k: sum(int(r[k]) for r in selected)
                              for k in ("visible", "reasoning_only", "capped_and_flagged")})
        pairs = [v for (s, _), v in windows.items() if stage == s]
        require(len(pairs) == 14 and all(len(v) == 2 for v in pairs), "replica count")
        totals[stage]["windows_passed"] = sum(map(all, pairs))
    return {"medians.csv": csv_bytes(report), "counts.json": canonical(totals)}


def chart(tables, profiles):
    """Show each metric on its own scale. Include the range and n in the adjacent CSV."""
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="780" viewBox="0 0 1040 780">',
             '<title>Engram on four B200 GPUs. Medians of ten bursts per workload</title>',
             '<rect width="1040" height="780" fill="#fbfaf6"/>',
             '<g font-family="Arial, sans-serif" font-size="16" fill="#142738">',
             '<text x="28" y="40" font-size="24" font-weight="bold">Engram on one four-GPU engine</text>',
             '<text x="28" y="68">Median of ten bursts per setting. Each row has a separate scale. KV capacity is a single observation.</text>']
    for i, name in enumerate(("Original", "GPU resident", "Restored")):
        lines.append(f'<text x="{455+i*190}" y="109" font-weight="bold">{name}</text>')
    items = []
    for n, budget, state, width in sorted(core.FULL + [(1024000, 128, "cold", 1)]):
        cell = f"{n}-{budget}-{state}-c{width}"
        desc = f"{n//1000}K / {budget} {state}"
        for metric, label in (("first_ms", "First text, ms"), ("decode_tps", "Decode, tokens/s"),
                              ("output_tps", "Output, tokens/s")):
            if (metric == "first_ms" and width == 1) or (
                    metric == "decode_tps" and width == 1 and n == 64000 and state == "cold") or (
                    metric == "output_tps" and n == 64000):
                items.append((f"{desc}, {width} stream{'s' if width > 1 else ''}   ·   {label}",
                              [t[cell][metric]["median"] for t in tables]))
    items.append(("KV capacity, million tokens", [profiles[a]["kv_tokens"] / 1e6 for a in ARMS]))
    for j, (label, values) in enumerate(items):
        y = 146 + 36*j
        lines.append(f'<text x="28" y="{y}">{label}</text>')
        for i, value in enumerate(values):
            x = 455 + i*190
            color = "#a34e21" if i == 1 else "#14675f"
            lines.append(f'<text x="{x}" y="{y}">{value:,.2f}</text>')
            lines.append(f'<rect x="{x}" y="{y+5}" width="{155*value/max(values):.2f}" height="5" fill="{color}"/>')
    return ("\n".join(lines + ["</g></svg>"]) + "\n").encode()


def focused(root):
    result = core.verify_bundle(root / "core")
    require(result == dict(source="live", outcome="inconclusive", candidate="E1"), "study identity")
    profiles = read(root / "profiles.json")
    tables, matched = [], []
    for arm in ARMS:
        folder = root / "core" / arm
        extra = root / "long" / arm
        data = million1214.verify(folder, extra, profiles[arm]["core_manifest"])
        matched.append([(r["trial"], r["ids_sha"], r["prompt_sha"], r["cached"])
                        for r in data["rows"]])
        table = read(folder / "summary.json")
        table.update(read(extra / "summary.json")["metrics"])
        tables.append(table)
    require(matched[0] == matched[1] == matched[2], "unmatched long trials")
    ranges = [["arm", "workload", "metric", "count", "min", "median", "max"]]
    metrics = [["workload", "metric", "n", *ARMS, "E1 vs A0 %", "E1 vs A1 %",
                "paired vs A0 %", "paired vs A1 %", "control drift %"]]
    for cell in sorted(tables[0]):
        for metric in sorted(tables[0][cell]):
            series = [t[cell][metric]["values"] for t in tables]
            values = list(map(median, series))
            for arm, seq in zip(ARMS, series):
                require(len(seq) == 10, "burst count")
                ranges.append([arm, cell, metric, len(seq), min(seq), median(seq), max(seq)])
            sign = -100 if metric.endswith("_ms") else 100
            changes = [sign * (values[1]/values[i] - 1) for i in (0, 2)]
            pairs = [median(sign * (n/o - 1) for n, o in zip(series[1], series[i]))
                     for i in (0, 2)]
            metrics.append([cell, metric, 10, *values, *changes, *pairs,
                            100*(values[2]/values[0] - 1)])
    require(len(metrics) == 53, "metric count")
    return {"metrics.csv": csv_bytes(metrics), "ranges.csv": csv_bytes(ranges),
            "engram.svg": chart(tables, profiles)}


def calculate(root):
    require(root.name in PINS and not root.is_symlink(), "unknown study or link")
    paths = list(root.rglob("*"))
    require(all(not p.is_symlink() and (p.is_file() or p.is_dir()) for p in paths),
            "non-regular entry")
    derived = {"medians.csv", "counts.json"} if root.name == PAIRED else {
        "metrics.csv", "ranges.csv", "engram.svg"}
    files = {p.relative_to(root).as_posix(): digest(p.read_bytes()) for p in paths if p.is_file()}
    inputs = {k: v for k, v in files.items() if k not in derived | {"SHA256SUMS"}}
    require(digest(canonical(inputs)) == PINS[root.name], "unreviewed inputs or incomplete inventory")
    return paired(root) if root.name == PAIRED else focused(root)


def verify(root, output=None):
    derived = calculate(root)
    for name, data in derived.items():
        require((root / name).read_bytes() == data, "derived result mismatch " + name)
    require((root / "SHA256SUMS").read_bytes() == core.bundle_files(root), "package checksum")
    if output is not None:
        require(not output.resolve().is_relative_to(root.resolve()), "output inside release")
        output.mkdir()
        for name, data in derived.items():
            (output / name).write_bytes(data)
    if root.name == PAIRED:
        return dict(groups=120, scheduled=27934, completed=27933, stages=read(root / "counts.json"))
    return dict(core=969, supplemental=30, timed=990, outcome="inconclusive")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, help="write recalculated tables to a new directory")
    args = parser.parse_args()
    print(json.dumps(verify(args.directory, args.output), sort_keys=True))
