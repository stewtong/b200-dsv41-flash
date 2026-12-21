"""Recompute the screen from anonymous request, counter and concurrency records."""
from pathlib import Path
from statistics import median
import hashlib
import json
import math

import adaptive_burst as ab
import adaptive_score as score

ROOT=Path(__file__).resolve().parents[1]


def require(ok, label):
    if not ok:
        raise ValueError(label)


def verify(root):
    root=Path(root)
    cfg=json.loads((ROOT/"configs/1214/adaptive-burst.json").read_text())
    metadata=json.loads((root/"workload.json").read_text())
    base=json.loads((ROOT/"configs/1214/baseline.json").read_text())
    for name in ("configs/1214/baseline.json","configs/1214/adaptive-burst.json",
                 "reproduce/adaptive_burst.py","reproduce/cold_burst.py","reproduce/mixed_load.py",
                 "reproduce/adaptive_score.py"):
        require(metadata["inputs"][name]==hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),
                "input drift")
    require(metadata["candidate_args"]==ab.candidate(base["args"]),"candidate")
    engine=metadata["engine"]
    require(engine["A0"]["graphs"]==engine["A1"]["graphs"],"fixed graph coverage")
    bursts=[]
    for arm in ("A0","B","A1"):
        require(engine[arm]["adaptive"] is (arm=="B"),"verification setting")
        data=json.loads((root/(arm+".json")).read_text())
        for (repeat,n),b in zip(ab.schedule(cfg),data,strict=True):
            require((b["arm"],b["repeat"],b["width"])==(arm,repeat,n),"schedule")
            require(len(b["rows"])==n,"burst coverage")
            for i,r in enumerate(b["rows"]):
                require(r["position"]==i and r["seed"]==cfg["seed"]+100000*repeat+n*100+i,
                        "unpaired prompt")
                require(0<=r["dispatch"]<r["end"],"elapsed time")
                if "first" in r:
                    require(r["dispatch"]<=r["first"]<=r["last"]<=r["end"],"content time")
            diff={k:b["after"][k]-b["before"][k] for k in ab.COUNTERS
                  if k in b["before"] and k in b["after"]}
            require(diff.keys()==b["delta"].keys() and
                    all(math.isfinite(x) and math.isclose(x,b["delta"][k],rel_tol=0,abs_tol=1e-8)
                        for k,x in diff.items()),"telemetry")
            require(all(b["other_engine_at_start"][k]>=0 for k in
                        ("num_requests_running","num_requests_waiting")),"other engine")
            require(all(t["t"]>=0 for t in b["samples"]),"samples")
            bursts.append(b)
    rows,comparisons=score.study(bursts)
    require(rows==json.loads((root/"bursts.json").read_text()),"burst scores")
    require(comparisons==json.loads((root/"comparisons.json").read_text()),"paired scores")
    c16=next(c for c in comparisons if c["width"]==16)
    for comparison in c16["comparisons"].values():
        values={k:[p[k] for p in comparison["pairs"]] for k in comparison["pairs"][0]}
        comparison["ranges"]={k:[min(v),max(v)] for k,v in values.items()}
        comparison["medians"]["break_even_pct"]=median(values["break_even_pct"])
    totals={}
    for arm in ("A0","B","A1"):
        subset=[b for b in bursts if b["arm"]==arm and b["repeat"] and b["width"]==16]
        samples=[s for b in subset for s in b["samples"]]
        totals[arm]={k:sum(b["delta"][k] for b in subset)
                     for k in ab.COUNTERS if k.startswith("spec_decode_") or
                     k in ("iteration_tokens_total_sum","num_preemptions_total")}
        totals[arm].update(samples=len(samples),full=sum(s["num_requests_running"]==16 for s in samples),
                           median_running=median(s["num_requests_running"] for s in samples),
                           median_waiting=median(s["num_requests_waiting"] for s in samples))
    return dict(bursts=len(rows), requests=sum(r["width"] for r in rows),
                warmups=sum(b["width"] for b in bursts if not b["repeat"]),
                invalid=sum(not r["valid"] for r in rows), c16=c16, c16_totals=totals)


if __name__=="__main__":
    print(json.dumps(verify(ROOT/"results/1214-adaptive-burst"),indent=2))
