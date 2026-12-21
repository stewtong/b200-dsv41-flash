"""Score per-block mixed-load effects. All inputs are window-relative seconds."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median

CONDITIONS = ((8192, 0), (8192, 7168), (65536, 0), (65536, 57344))


def successful(r):
    return (not r["error"] and r["status"] == 200 and r.get("finish")
            and (r.get("tokens") or 0) > 0)


def batch_stats(rows, duration=90):
    jobs = [r for r in rows if r["kind"] == "batch"]
    start = sum(r["dispatch"] < 0 <= r["end"] for r in jobs)
    end = sum(r["dispatch"] < duration <= r["end"] for r in jobs)
    done = [r for r in jobs if successful(r) and 0 <= r["end"] < duration]
    late = [r for r in jobs if successful(r) and r["end"] >= duration]
    tokens = sum(r["tokens"] for r in done)
    # Sensitivity only. A job crossing a boundary can contribute anywhere
    # between zero and all of its output tokens to the scored interval.
    floor = sum(r["tokens"] for r in done if r["dispatch"] >= 0)
    ceil = tokens + sum(r["tokens"] for r in late)
    return dict(start=start, end=end, late=len(late), done=len(done), rate=tokens/duration,
                floor=floor/duration, ceil=ceil/duration)


def group(rows, users):
    if (len(rows) != users or any(r.get("first") is None or not successful(r)
                                 or r["input"] != r["length"] for r in rows)):
        return None
    waits = [1000*(r["first"]-r["dispatch"]) for r in rows]
    return dict(wait=median(waits),
                last=1000*(max(r["first"] for r in rows)-min(r["dispatch"] for r in rows)),
                uncached=[r["input"]-r["cached"] if r.get("cached") is not None else None
                          for r in rows])


def score(rows):
    windows, turns = defaultdict(list), defaultdict(list)
    for r in rows:
        key = (r["block"], r["batch"], r["users"])
        windows[key].append(r)
        if r["kind"] == "turn":
            turns[key+(r["length"], r["target"])].append(r)
    batch = {k: batch_stats(v) for k, v in windows.items() if k[1]}
    results = []
    for block in sorted({k[0] for k in windows}):
        for n in (1, 4):
            row = dict(block=block, users=n)
            rates, penalties, exposure = [], {}, {}
            for length, shared in CONDITIONS:
                a, b = [group(turns[block, load, n, length, shared], n) for load in (0, 36)]
                name = str(length) + ("_primed" if shared else "_fresh")
                if not a or not b or a["wait"] <= 0:
                    continue
                d = b["wait"]-a["wait"]
                penalties[name] = d
                exposure[name] = all(v == 8192 for v in a["uncached"]+b["uncached"])
                rates.append(100*d/a["wait"])
                row.update({name+"_alone": a["wait"], name+"_mixed": b["wait"],
                            name+"_last_alone": a["last"], name+"_last_mixed": b["last"],
                            name+"_D": d})
            for field, x, y in (("H1", "65536_fresh", "8192_fresh"),
                                ("H2_short", "8192_fresh", "8192_primed"),
                                ("H2_long", "65536_fresh", "65536_primed"),
                                ("same_uncached", "65536_primed", "8192_fresh")):
                if x in penalties and y in penalties:
                    if field != "same_uncached" or (exposure[x] and exposure[y]):
                        row[field] = penalties[x]-penalties[y]
            solo, mixed = (batch.get((block, 36, u)) for u in (0, n))
            if len(rates) == 4 and solo and mixed and solo["rate"] > 0:
                loss = 100*(1-mixed["rate"]/solo["rate"])
                row.update(wait_pct=mean(rates), batch_loss_pct=loss, H3=mean(rates)-loss,
                           batch_alone=solo["rate"], batch_mixed=mixed["rate"])
                if solo["floor"] > 0:
                    row["H3_low"] = mean(rates)-100*(1-mixed["floor"]/solo["ceil"])
                    row["H3_high"] = mean(rates)-100*(1-mixed["ceil"]/solo["floor"])
            results.append(row)
    return results


def describe(results):
    for n in (1, 4):
        for metric in ("H1", "H2_short", "H2_long", "same_uncached", "wait_pct",
                       "batch_loss_pct", "H3", "H3_low", "H3_high"):
            xs = [r[metric] for r in results if r["users"] == n and metric in r]
            if xs:
                yield dict(users=n, metric=metric, pairs=len(xs), positive=sum(x>0 for x in xs),
                           median=median(xs), minimum=min(xs), maximum=max(xs))


def load(path):
    with Path(path).open(newline="") as src:
        if Path(path).suffix == ".jsonl":
            for line in src:
                yield json.loads(line)
            return
        for r in csv.DictReader(src):
            for k, v in r.items():
                if k not in ("kind", "finish", "error"):
                    r[k] = (float(v) if k in ("dispatch","first","last","end","lead_to_start")
                            else int(v)) if v else None
            yield r


def table(rows, path):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w", newline="") as dst:
        writer = csv.DictWriter(dst, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("requests")
    p.add_argument("--blocks")
    args = p.parse_args()
    results = score(load(args.requests))
    if args.blocks:
        table(results, args.blocks)
    print(json.dumps(list(describe(results)), indent=2))
