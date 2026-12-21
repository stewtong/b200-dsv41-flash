"""Compare matched decode bursts on a single isolated Chat Completions engine."""
import argparse
import concurrent.futures as cf
import json
from pathlib import Path
import random
import threading
import time
import uuid

import mixed_load as ml

SPEC = ("drafts", "draft_tokens", "verified_tokens", "accepted_tokens")
COUNTERS = ["spec_decode_num_"+k+"_total" for k in SPEC] + [
    "num_preemptions_total", "prefix_cache_hits_total", "generation_tokens_total",
    "iteration_tokens_total_count", "iteration_tokens_total_sum", "request_success_total",
    "request_queue_time_seconds_sum", "request_prefill_time_seconds_sum",
    "request_decode_time_seconds_sum"]
GAUGES = ["num_requests_running", "num_requests_waiting", "kv_cache_usage_perc"]


def candidate(args):
    result = list(args)
    pos = result.index("--speculative-config")+1
    settings = json.loads(result[pos])
    if (settings.get("enable_adaptive_verification") is not False or
            settings["num_speculative_tokens"] != 5 or settings["method"] != "dspark"):
        raise ValueError("expected fixed DSpark K5")
    settings["enable_adaptive_verification"] = True
    result[pos] = json.dumps(settings, sort_keys=True, separators=(",", ":"))
    return result


def schedule(cfg):
    rng = random.Random(cfg["seed"])
    yield 0, cfg["warmup"]
    for i in range(1, cfg["sets"]+1):
        sizes = cfg["widths"].copy()
        rng.shuffle(sizes)
        for size in sizes:
            yield i, size


def snapshot(base):
    conn, path = ml.cb.connect(base)
    conn.timeout = 3
    try:
        conn.request("GET", path+"/metrics", headers=ml.cb.headers())
        response = conn.getresponse()
        if response.status != 200:
            return {}
        values = {}
        for line in response.read().decode().splitlines():
            if not line.startswith("vllm:"):
                continue
            name = line[5:].split("{",1)[0].split()[0]
            if name in COUNTERS or name in GAUGES:
                values[name] = values.get(name, 0) + float(line.rsplit(" ",1)[1])
        return values
    except (OSError, ValueError, ml.cb.http.client.HTTPException):
        return {}
    finally:
        conn.close()


def burst(base, model, geometry, cfg, arm, repeat, width):
    inputs = []
    for i in range(width):
        seed = cfg["seed"] + 100000*repeat + width*100 + i
        body = ml.body_for(model, geometry, seed, cfg["input"], cfg["output"], uuid.uuid4().hex)
        inputs.append((i, seed, ml.cb.encode(body), uuid.uuid4().hex))
    barrier = threading.Barrier(width)
    before = snapshot(base)
    origin = time.monotonic()

    def clock():
        return time.monotonic()-origin

    def worker(item):
        i, seed, payload, sid = item
        row = ml.stream(base, payload, sid, clock, barrier, timeout=cfg["timeout"])
        row.update(position=i, seed=seed)
        return row

    samples = []
    with cf.ThreadPoolExecutor(max_workers=width) as pool:
        pending = [pool.submit(worker, item) for item in inputs]
        while not all(f.done() for f in pending):
            time.sleep(cfg["sample_period"])
            sample = snapshot(base)
            samples.append(dict(t=clock(), **{k:sample.get(k) for k in GAUGES}))
        rows = [f.result() for f in pending]
    # Prometheus counters can lag the final SSE event. Keep this wait outside timing.
    after = {}
    for _ in range(12):
        after = snapshot(base)
        if (after.get("request_success_total", 0)-before.get("request_success_total", 0)
                >= width and after.get("num_requests_running") == 0):
            break
        time.sleep(0.25)
    delta = {k: after[k]-before[k] for k in COUNTERS if k in before and k in after}
    return dict(arm=arm, repeat=repeat, width=width, rows=rows, samples=samples,
                delta=delta, before=before, after=after)


def run(base, model, cfg, arm, output, progress=lambda *_: None):
    geometry = ml.layout(base, model)
    ml.verify_layout(base, model, geometry, dict(seed=cfg["seed"], conditions=[[cfg["input"],0]]))
    with Path(output).open("x") as log:
        for repeat, width in schedule(cfg):
            progress(arm, repeat, width)
            row = burst(base, model, geometry, cfg, arm, repeat, width)
            print(json.dumps(row, separators=(",",":")), file=log, flush=True)
            print(arm, repeat, width, sum(not r["error"] for r in row["rows"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=["A0","B","A1"], required=True)
    for name in ("base","model","config","out"):
        parser.add_argument("--"+name, required=True)
    a = parser.parse_args()
    run(a.base,a.model,json.loads(Path(a.config).read_text()),a.arm,a.out)
