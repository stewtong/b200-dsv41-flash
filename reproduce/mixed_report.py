"""Verify matched mixed-load rows and plot the primary paired wait comparison."""
from pathlib import Path
import argparse
import collections
import csv
import hashlib
import json
import math
from statistics import median
import tempfile

import mixed_load as ml
import mixed_score as ms

ROOT = Path(__file__).resolve().parents[1]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify(root):
    root = Path(root)
    config = json.loads((ROOT/"configs/1214/mixed-load.json").read_text())
    inputs = json.loads((root/"workload.json").read_text())["inputs"]
    for name in ("configs/1214/baseline.json","configs/1214/mixed-load.json",
                 "reproduce/cold_burst.py","reproduce/mixed_load.py","reproduce/mixed_score.py"):
        check(hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == inputs[name], "input drift")
    rows = list(ms.load(root/"requests.csv"))
    with (root/"windows.csv").open() as src:
        windows = list(csv.DictReader(src))
    by_window = collections.defaultdict(list)
    for row in rows:
        by_window[row["block"], row["window"]].append(row)
        check(row["kind"] in ("turn","prime","batch") and
              row["dispatch"] <= row["end"] and row["replica"] in (0,1,None), "timing or context")
        if row["first"] is not None:
            check(row["dispatch"] <= row["first"] <= row["last"] <= row["end"], "first content")
        if not row["error"]:
            check(row["status"] == 200 and row["input"] == row["length"] and
                  0 < row["tokens"] <= row["budget"] and row["finish"], "invalid completion")
    check(len(by_window) == len(windows) == 40, "window count")
    for w, spec in zip(windows, ml.schedule(config), strict=True):
        key = int(w["block"]), int(w["window"])
        group = by_window[key]
        check(group and all(int(w[k]) == spec[k] for k in ("block","window","batch","users")),
              "window order")
        check(all(all(r[k] == spec[k] for k in ("batch","users")) for r in group), "arm")
        ids = set()
        for r in group:
            identity = r["kind"], r["index"]
            check(identity not in ids, "duplicate")
            ids.add(identity)
            if r["kind"] == "batch":
                check(spec["batch"] and r["length"] == 8192 and r["budget"] == 1024 and
                      r["dispatch"] < 90 and r["target"] == 0, "batch")
                continue
            i, lane = divmod(r["index"], 4)
            check(0 <= i < 4 and lane < spec["users"] and i == r["slot"] and
                  spec["order"][i] == [r["length"],r["target"]], "prompt")
            if r["kind"] == "prime":
                check(r["target"] and r["budget"] == 1 and
                      r["end"] <= r["lead_to_start"] - 14.99, "prime")
            else:
                check(r["budget"] == 512 and r["dispatch"] >= config["offsets"][i], "turn")
        check(sum(r["kind"] == "turn" for r in group) == 4*spec["users"] and
              sum(r["kind"] == "prime" for r in group) == 2*spec["users"], "arrivals")
        check(bool(spec["batch"]) == any(r["kind"]=="batch" for r in group), "batch coverage")
        for k, v in ms.batch_stats(group).items():
            check(math.isclose(float(w[k]),v,rel_tol=1e-10), "boundary totals")
    results = ms.score(rows)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"blocks.csv"
        ms.table(results, path)
        check(path.read_bytes() == (root/"blocks.csv").read_bytes(), "paired effects")
    return dict(windows=len(windows), interactive=sum(r["kind"]=="turn" for r in rows),
                batch=sum(r["kind"]=="batch" for r in rows), errors=sum(bool(r["error"]) for r in rows),
                contrasts=list(ms.describe(results)))


def chart(results):
    pairs = [r for r in results if r["users"]==1 and "H2_long" in r]
    a, b = "65536_fresh_D", "65536_primed_D"
    values = [r[k] for r in pairs for k in (a,b)]
    lo, hi = min([0]+values), max([1]+values)
    step = max(1,math.ceil((hi-lo)/5/50)*50)
    lo, hi = math.floor(lo/step)*step, math.ceil(hi/step)*step
    def scale(v):
        return 135 + 635*(v-lo)/(hi-lo)
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="536" viewBox="0 0 960 536">',
           '<title>Extra wait under 36 batch jobs, one user at 65,536 tokens</title>',
           '<rect width="100%" height="100%" fill="#ffffff"/>',
           '<g font-family="DejaVu Sans, sans-serif" font-size="15" fill="#1b3244">',
           '<text x="30" y="37" font-size="23" font-weight="bold">Extra wait for first visible text under batch load</text>',
           '<text x="30" y="66">One user, 65,536 input tokens. Each row pairs two changes from interactive-only service.</text>',
           '<circle cx="42" cy="99" r="6" fill="#a74717"/><text x="57" y="104">Fresh</text>',
           '<rect x="162" y="93" width="12" height="12" fill="#087873"/><text x="183" y="104">Primed for 87.5% reuse</text>',
           '<text x="930" y="104" text-anchor="end">Fresh minus primed</text>']
    for tick in range(lo,hi+1,step):
        x = scale(tick)
        color = "#6a8190" if not tick else "#dae2e7"
        out.append(f'<path d="M{x:.1f} 120 V465" stroke="{color}"/>')
        out.append(f'<text x="{x:.1f}" y="488" text-anchor="middle">{tick:,}</text>')
    for r in pairs:
        y = 100+43*r["block"]
        u,v = scale(r[a]),scale(r[b])
        out.extend((f'<text x="30" y="{y+5}">Block {r["block"]}</text>',
                    f'<path d="M{u:.1f} {y-3} L{v:.1f} {y+3}" stroke="#9aabb6" stroke-width="3"/>',
                    f'<circle cx="{u:.1f}" cy="{y-3}" r="7" fill="#a74717"/>',
                    f'<rect x="{v-6:.1f}" y="{y-3}" width="12" height="12" fill="#087873"/>',
                    f'<text x="930" y="{y+5}" text-anchor="end">{r["H2_long"]:+,.0f} ms</text>'))
    out += ['<text x="450" y="521" text-anchor="middle">Mixed wait minus interactive-only wait (ms)</text>',
            '</g></svg>']
    return "\n".join(out)+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--svg", type=Path, required=True)
    args = p.parse_args()
    folder = ROOT/"results/1214-mixed-load"
    verify(folder)
    args.svg.write_text(chart(ms.score(ms.load(folder/"requests.csv"))))
