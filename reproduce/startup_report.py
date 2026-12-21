"""Check the recorded workload and regenerate the per-burst startup table."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median

from cold_burst import schedule
from startup1214 import read_csv, render, timelines

ROOT = Path(__file__).resolve().parents[1]


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def check_rows(rows, expected, budget):
    data = list(timelines(rows))
    require([(name, len(points)) for name, _, points in data] == expected, "schedule")
    for r in rows:
        require(r["status"] == "200" and not r["error"] and r["finish"] == "length", "stream")
        require(r["input"] == "65536" and int(r["tokens"]) == budget and r["cached"] == "0",
                "length or cache")
        end = float(r["end"])
        require(float(r["first"]) <= float(r["last"]) <= end and math.isfinite(end), "terminal")
        require(r["replica"] in ("0", "1") and 0 <= float(r["observer_first"]) <= end,
                "observer")
    return data


def summarize(rows, data):
    gaps = []
    bursts = []
    for name, spread, points in data:
        group = [r for r in rows if r["burst"] == name]
        duration = max(float(r["end"]) for r in group) - min(float(r["dispatch"]) for r in group)
        counts = []
        for worker in ("0", "1"):
            times = [t for t, replica in points if replica == worker]
            counts.append(len(times))
            gaps.extend(b - a for a, b in zip(times, times[1:]))
        bursts.append(dict(burst=name, split=counts, dispatch_ms=round(spread, 2),
                           earliest_ms=round(points[0][0]), latest_ms=round(points[-1][0]),
                           span_ms=round(points[-1][0] - points[0][0]),
                           output_per_s=round(sum(int(r["tokens"]) for r in group) / duration),
                           order="".join(r for _, r in points)))
    return dict(bursts=bursts, within_replica_gaps=len(gaps), median_gap_ms=round(median(gaps), 1))


def verify(root):
    config = json.loads((root / "workload.json").read_text())
    for field, path in (("client_sha256", "reproduce/cold_burst.py"),
                        ("baseline_sha256", "configs/1214/baseline.json")):
        require(hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == config[field], field)
    require([config[k] for k in ("blocks", "seed", "input_tokens", "output_tokens",
                                 "warmup_output_tokens")] == [6, 12142026, 65536, 1024, 32], "recipe")
    expected = list(schedule(6))
    warm = list(read_csv(root / "warmup.csv"))
    rows = list(read_csv(root / "requests.csv"))
    check_rows(warm, expected[:1], 32)
    data = check_rows(rows, expected[1:], 1024)
    require(len({r["prompt_sha256"] for r in rows + warm}) == 62, "duplicate prompt")
    overlap = list(read_csv(root / "overlap.csv"))
    require([(r["burst"], r["overlap"]) for r in overlap] == [(b, "1") for b, _ in expected],
            "shared traffic")
    counts = list(read_csv(root / "historical-counts.csv"))
    require([(r["stage"], int(r["order"]), int(r["replica"])) for r in counts] ==
            [(s, n, i) for s in ("C_before", "C_restore") for n in (4, 8, 12) for i in (0, 1)],
            "historical coverage")
    for r in counts:
        n = 5 if r["replica"] == "0" else 3
        require(int(r["completed"]) == n and int(r["output_tokens"]) == 2048*n
                and int(r["cache_hits"]) == 0, "historical counters")
    return summarize(rows, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--svg", type=Path)
    args = parser.parse_args()
    package = ROOT / "results/1214-startup"
    result = verify(package)
    print(json.dumps(result, indent=2))
    if args.svg:
        chart = []
        for name, spread, points in timelines(read_csv(package / "requests.csv")):
            if len(points) == 8:
                left = sum(replica == "0" for _, replica in points)
                label = f"Block {name[1]}  ({left} / {8-left})"
                chart.append((label, spread, points))
        render(chart, args.svg)
