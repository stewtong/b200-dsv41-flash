"""Independent per-width comparisons with the opening and restored controls."""
from math import ceil
from statistics import median
import argparse
import json
from pathlib import Path


METRICS = ("throughput", "visible_ms", "completion_p95_ms")


def summarize(burst, timeout=180):
    rows = burst["rows"]
    n = burst["width"]
    start = min(r["dispatch"] for r in rows)
    stop = min(start+timeout, max(r["end"] for r in rows))
    good = [r for r in rows if not r["error"] and r.get("status")==200 and
            r.get("finish") and r["end"] <= start+timeout]
    waits = [1000*(r["first"]-r["dispatch"]) for r in good if r.get("first") is not None]
    completions = sorted(1000*(r["end"]-r["dispatch"]) for r in good)
    valid = (n == len(rows) == len(good) == len(waits) and
             len(set(r["position"] for r in rows))==n and
             all(r["tokens"]==2048 and r["input"]==64000 and r.get("cached")==0
                 and r["finish"]=="length" for r in good) and
             max(r["dispatch"] for r in rows)<min(r["end"] for r in rows))
    counters = burst.get("delta", {})
    if counters.get("request_success_total", n) != n:
        valid = False
    steps, draft, verified, accepted = [counters.get("spec_decode_num_"+s+"_total")
                                        for s in ("drafts","draft_tokens","verified_tokens","accepted_tokens")]
    return dict(arm=burst["arm"], repeat=burst["repeat"], width=n, valid=valid,
                errors=n-len(good), seconds=stop-start,
                throughput=sum(r["tokens"] for r in good)/(stop-start),
                visible_ms=median(waits) if waits else None,
                completion_p95_ms=completions[ceil(.95*n)-1] if len(good)==n else None,
                slowest_ms=max(completions) if completions else None,
                steps=steps, draft=draft, verified=verified, accepted=accepted,
                skip_pct=100*(1-verified/draft) if draft and verified is not None else None)


def compare(rows, width, sets=5):
    group = [r for r in rows if r["width"]==width and r["repeat"]]
    index = {(r["arm"],r["repeat"]):r for r in group}
    expected = {(arm,i) for arm in ("A0","B","A1") for i in range(1,sets+1)}
    if len(index)!=len(group) or set(index)!=expected or not all(r["valid"] for r in group):
        return dict(width=width, verdict="incomplete", advance=False)
    comparisons = {}
    for arm,ref in (("A1","A0"),("B","A0"),("B","A1")):
        pairs = []
        for i in range(1,sets+1):
            a,b = index[ref,i],index[arm,i]
            row = {k:100*(b[k]-a[k])/a[k] for k in METRICS}
            if a["steps"] and b["steps"]:
                row["break_even_pct"] = 100*(1-a["steps"]/b["steps"])
            pairs.append(row)
        comparisons[arm+"_vs_"+ref] = dict(
            pairs=pairs, wins=sum(p["throughput"]>0 for p in pairs),
            medians={k:median(p[k] for p in pairs) for k in METRICS})
    drift = any(abs(x)>5 for x in comparisons["A1_vs_A0"]["medians"].values())
    def passes(entry):
        m = entry["medians"]
        return (entry["wins"]>=4 and m["throughput"]>=5 and
                m["visible_ms"]<=5 and m["completion_p95_ms"]<=5)
    win = not drift and all(passes(comparisons["B_vs_"+k]) for k in ("A0","A1"))
    return dict(width=width, comparisons=comparisons, advance=width==16 and win,
                verdict="inconclusive" if drift else ("qualifies" if win else "below threshold"))


def study(bursts):
    rows = [summarize(b) for b in bursts if b["repeat"]]
    return rows,[compare(rows,n) for n in (1,4,8,16,32)]


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("files",nargs="+")
    args=p.parse_args()
    bursts=[json.loads(line) for f in args.files for line in Path(f).read_text().splitlines()]
    print(json.dumps(study(bursts)[1],indent=2,allow_nan=False))
