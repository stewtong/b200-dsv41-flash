"""Matched mixed-load windows on a streaming Chat Completions server."""
import argparse
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import random
import threading
import time
import uuid

import cold_burst as cb


def schedule(cfg):
    rng = random.Random(cfg["seed"])
    order = cfg["conditions"].copy()
    rng.shuffle(order)
    rotations = list(range(4)) * 2
    rng.shuffle(rotations)
    assert len(rotations) == cfg["blocks"]
    for b, i in enumerate(rotations, 1):
        windows = cfg["windows"].copy()
        rng.shuffle(windows)
        for w, (batch, users) in enumerate(windows, 1):
            yield dict(block=b, window=w, batch=batch, users=users,
                       order=order[i:] + order[:i])


def fields(model, words):
    content = ("Record. " + " ".join(words) +
               "\nList the positive integers in order starting at one. Continue until stopped.")
    return dict(model=model, messages=[dict(role="user", content=content)],
                chat_template_kwargs=dict(thinking=False), add_generation_prompt=True)


def tokenize(base, body):
    conn, prefix = cb.connect(base)
    try:
        conn.request("POST", prefix + "/tokenize", cb.encode(body), cb.headers())
        res = conn.getresponse()
        if res.status != 200:
            raise ValueError("tokenization unavailable")
        return json.load(res)["tokens"]
    finally:
        conn.close()


def layout(base, model):
    # Each word with its leading space must encode to a single distinct token.
    a = tokenize(base, fields(model, cb.WORDS))
    b = tokenize(base, fields(model, cb.WORDS[1:] + cb.WORDS[:1]))
    diff = [i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1]]
    if len(a) != len(b) or not diff or diff != list(range(diff[0], diff[0]+len(cb.WORDS))):
        raise ValueError("adapt word list to tokenizer")
    return diff[0], len(a) - len(cb.WORDS)


def body_for(model, geometry, seed, length, budget, salt, shared=0, prime=False, rotation=0):
    left, overhead = geometry
    words = random.Random(seed).choices(cb.WORDS, k=length-overhead)
    if rotation:
        # Isolate the first cache block even when a router ignores cache_salt.
        words[0] = cb.WORDS[(cb.WORDS.index(words[0])+rotation) % len(cb.WORDS)]
    if prime:
        j = shared - left
        words[j] = cb.WORDS[(cb.WORDS.index(words[j])+1) % len(cb.WORDS)]
        words[j+1:] = random.Random(seed+1).choices(cb.WORDS, k=len(words)-j-1)
    return dict(fields(model, words), temperature=0, seed=seed, max_tokens=budget,
                stream=True, stream_options={"include_usage": True},
                ignore_eos=True, cache_salt=salt)


def verify_layout(base, model, geometry, cfg):
    for length, shared in cfg["conditions"]:
        ids = []
        for prime in ([False, True] if shared else [False]):
            data = body_for(model, geometry, cfg["seed"], length, 1, "example", shared, prime)
            tokens = tokenize(base, {k: data[k] for k in fields(model, [])})
            if len(tokens) != length:
                raise ValueError("rendered length")
            ids.append(tokens)
        if shared and (ids[0][:shared] != ids[1][:shared] or ids[0][shared] == ids[1][shared]):
            raise ValueError("rendered prefix")


def stream(base, payload, session, clock, barrier=None, cutoff=None, timeout=150):
    connection, path = cb.connect(base)
    connection.timeout = timeout
    headers = dict(cb.headers(), **{"X-Session-Id": session})
    row = dict(error="")
    try:
        if barrier:
            barrier.wait(timeout=20)
        row["dispatch"] = clock()
        if cutoff is not None and row["dispatch"] >= cutoff:
            return None
        connection.request("POST", path + "/v1/chat/completions", payload, headers)
        response = connection.getresponse()
        row["status"] = response.status
        if response.status != 200:
            raise RuntimeError("HTTP failure")
        cb.consume(response, row, clock)
        if not row.get("finish") or not row.get("tokens") or not row.get("input"):
            row["error"] = "incomplete"
    except Exception as exc:
        row["error"] = type(exc).__name__
    finally:
        row.setdefault("end", clock())
        connection.close()
    return row


def run_window(base, model, geometry, cfg, spec, namespace, record, observe):
    b, w, n = spec["block"], spec["window"], spec["users"]
    lead, duration = cfg["lead"], cfg["seconds"]
    stamp = dict(block=b, window=w, users=n, batch=spec["batch"])
    serial = iter(range(1_000_000))
    lock = threading.Lock()

    def prepare(kind, index, length, shared, budget, slot=-1):
        job = "batch" if kind == "batch" else "turn"
        key = f"{namespace}/{b}/{job}/{index}"
        seed = cfg["prompt_seed"] + b * 1000000 + index + (0 if job == "batch" else 900000)
        session = hashlib.sha256(key.encode()).hexdigest()[:32]
        salt = hashlib.sha256(f"{key}/{w}".encode()).hexdigest()
        body = body_for(model, geometry, seed, length, budget, salt, shared, kind == "prime",
                        w if cfg["rotate_first_word"] else 0)
        return (dict(stamp, kind=kind, index=index, slot=slot, length=length,
                     target=shared, budget=budget), cb.encode(body), session)

    groups, primes = [], []
    for slot, (length, shared) in enumerate(spec["order"]):
        group = []
        for user in range(n):
            i = slot*4 + user
            group.append(prepare("turn", i, length, shared, cfg["interactive_output"], slot))
            if shared:
                primes.append(prepare("prime", i, length, shared, 1, slot))
        groups.append(group)

    def clock():
        return time.monotonic() - origin

    def send(item, barrier=None):
        meta, payload, session = item
        batch = meta["kind"] == "batch"
        row = stream(base, payload, session, clock, barrier, duration if batch else None)
        if row is not None:
            with lock:
                record(dict(meta, **row, session=session, epoch=epoch))
        return row

    def batch_item():
        return prepare("batch", next(serial), cfg["batch_input"], 0, cfg["batch_output"])

    def loop(first):
        item = first
        while clock() < duration:
            result = send(item)
            if result is None:
                break
            if result["error"]:
                time.sleep(0.25)
            if clock() < duration:
                item = batch_item()

    def wait(t):
        time.sleep(max(0, t-clock()))

    initial = [batch_item() for _ in range(spec["batch"])]
    with cf.ThreadPoolExecutor(max_workers=len(initial)+20) as pool:
        origin, epoch = time.monotonic(), time.time()
        list(pool.map(send, primes))
        origin, epoch = time.monotonic()+lead, time.time()+lead
        futures = [pool.submit(loop, item) for item in initial]
        wait(0)
        futures.append(pool.submit(observe, spec, epoch, "start"))
        if n:
            for offset, group in zip(cfg["offsets"], groups):
                wait(offset)
                barrier = threading.Barrier(n)
                futures.extend(pool.submit(send, item, barrier) for item in group)
        wait(duration)
        observe(spec, epoch, "cutoff")
        for future in futures:
            future.result()
    observe(spec, epoch, "drained")


def run(args, observe=lambda *_: None):
    cfg = json.loads(Path(args.config).read_text())
    plan = list(schedule(cfg))
    geometry = layout(args.base, args.model)
    verify_layout(args.base, args.model, geometry, cfg)
    print("verified token layout", geometry, flush=True)
    if args.check:
        return
    namespace = uuid.uuid4().hex
    out = Path(args.out)
    out.mkdir(mode=0o700)
    (out / "plan.json").write_text(json.dumps(dict(config=cfg, windows=plan, layout=geometry)))
    with (out / "requests.jsonl").open("x") as log:
        def record(row):
            print(json.dumps(row, separators=(",", ":")), file=log, flush=True)
        for spec in plan:
            if (spec["block"], spec["window"]) < (args.block, args.window):
                continue
            if time.time() + cfg["lead"] + cfg["seconds"] + 180 > args.deadline:
                raise TimeoutError("insufficient time for another window")
            print(time.time(), spec["block"], spec["window"], "start", flush=True)
            run_window(args.base, args.model, geometry, cfg, spec, namespace, record, observe)
            os.fsync(log.fileno())
            print(time.time(), spec["block"], spec["window"], "complete", flush=True)


def arguments():
    p = argparse.ArgumentParser()
    for k in ("base", "model", "config", "out"):
        p.add_argument("--" + k, required=True)
    p.add_argument("--check", action="store_true")
    p.add_argument("--deadline", type=float, default=float("inf"))
    p.add_argument("--block", type=int, default=1)
    p.add_argument("--window", type=int, default=1)
    return p.parse_args()


if __name__ == "__main__":
    run(arguments())
