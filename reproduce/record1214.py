"""Record fixed-output SSE and sentinel retrieval on a private loopback engine."""
import argparse
import concurrent.futures
import fcntl
import http.client
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import replay1214 as rp
from replay1214 import canonical, digest, put, read, require

CHECKS = ("tools", "vision", "fast", "think", "continuation", "cache", "streaming",
          "telemetry", "context")
OBSERVATIONS = ("worker", "effective_flags", "topology", "driver", "cuda", "backend",
                "engram", "graph_coverage", "startup_seconds", "peak_memory",
                "speculation", "cpu_affinity", "tokenizer_revision", "template_sha",
                "evidence_sha", "attribution_sha", "telemetry_sha")


def source_hash():
    return digest(Path(__file__).read_bytes() + Path(rp.__file__).read_bytes())


def validate_identity(info):
    require(set(info) == set(OBSERVATIONS) | {"window", "arm", "mode", "seed", "revision",
            "image", "version", "tp", "replica", "gpus", "limit", "kv_tokens", "checks",
            "served_model"}, "observation schema")
    require(isinstance(info["worker"], str) and isinstance(info["served_model"], str),
            "expected worker and served model")
    require(info["arm"] in rp.VARIANTS and info["mode"] in ("screen", "full"),
            "invalid arm or mode")
    require(info["image"] == rp.IMAGE and info["revision"] == rp.REVISION and
            info["version"] == "0.35.0" and info["tp"] == 4 and info["replica"] == 1
            and info["gpus"] == [4, 5, 6, 7] and info["limit"] == rp.LIMIT
            and info["kv_tokens"] >= rp.LIMIT, "wrong profile or insufficient KV")
    require(re.fullmatch(r"[A-Za-z0-9_-]{1,80}", info["window"]), "window")
    require(all(info[k] for k in OBSERVATIONS), "missing operator observation")
    require(isinstance(info["effective_flags"], list)
            and all(isinstance(v, str) for v in info["effective_flags"]), "effective flags")
    require(info["tokenizer_revision"] == rp.REVISION, "tokenizer mismatch")
    for key in ("template_sha", "evidence_sha", "telemetry_sha", "attribution_sha"):
        require(rp.is_hash(info[key]), "invalid observation digest")
    require(set(info["checks"]) == set(CHECKS) and
            all(type(v) is bool for v in info["checks"].values()), "check inventory")


def metadata(info, source):
    validate_identity(info)
    m = dict(schema=rp.SCHEMA, source=source, arm=info["arm"], mode=info["mode"],
             seed=info["seed"], revision=rp.REVISION, image=rp.IMAGE,
             window_sha=digest(info["window"].encode()), recorder_sha=source_hash(),
             profile_sha=digest(canonical(info["effective_flags"])), qualifications=info["checks"])
    rp.validate_profile(m)
    m["schedule_sha"] = digest(canonical(rp.specs(m)))
    return m


def fixture_info(window, arm, mode, seed):
    info = dict.fromkeys(OBSERVATIONS, "synthetic")
    info.update(window=window, arm=arm, mode=mode, seed=seed, revision=rp.REVISION, served_model="fixture",
                image=rp.IMAGE, version="0.35.0", tp=4, replica=1, gpus=[4, 5, 6, 7],
                kv_tokens=rp.LIMIT, limit=rp.LIMIT, tokenizer_revision=rp.REVISION,
                effective_flags=["fixture", "control" if arm in ("A0", "A1") else arm],
                checks=dict.fromkeys(CHECKS, False))
    for k in ("template_sha", "evidence_sha", "telemetry_sha", "attribution_sha"):
        info[k] = digest(k.encode())
    return info


def template():
    """Supply expected baseline pins but require actual observations before dispatch."""
    folder = Path(__file__).resolve().parent
    if (folder.parents[1]/"recipes.json").is_file():
        args = read(folder.parents[1]/"recipes.json")["argv"]
        flags = args[args.index("serve"):]
    else:
        flags = read(folder.parent/"configs/1214/baseline.json")["args"]
    out = fixture_info("", "A0", "full", 1214)
    out.update(dict.fromkeys(OBSERVATIONS, ""))
    out.update(served_model="", kv_tokens=0, effective_flags=flags)
    return out


def recipe(t):
    """The seed and trial select text independently of the candidate profile."""
    tag = digest(canonical(t))
    codes = [str(int(tag[i:i+6], 16) % 900000 + 100000) for i in (0, 6, 12)]
    return tag, codes


def post(path, obj):
    # No ambient proxies, redirects, remote targets, credentials or stored request headers.
    conn = http.client.HTTPConnection("127.0.0.1", 31001, timeout=600)
    try:
        conn.request("POST", path, canonical(obj), {"Content-Type": "application/json"})
        response = conn.getresponse()
        require(response.status == 200, "non-200")
        if path == "/tokenize":
            ids = json.load(response)["tokens"]
            require(ids and all(type(i) is int and i >= 0 for i in ids), "tokenizer")
            return ids
        return parse_stream(response, obj["model"])
    finally:
        conn.close()


def framing(model):
    """Resolve the served Fast user and generation boundaries inside the input budget."""
    marker = "MARKER_2350"
    plain = post("/tokenize", dict(model=model, prompt=marker, add_special_tokens=False))
    full = post("/tokenize", dict(model=model, messages=[dict(role="user", content=marker)],
                                  chat_template_kwargs=dict(thinking=False), add_generation_prompt=True))
    positions = [i for i in range(len(full)) if full[i:i+len(plain)] == plain]
    require(len(positions) == 1, "ambiguous user boundary")
    start = positions[0]
    end = start + len(plain)
    require(0 < start < end < len(full), "missing generation framing")
    return full[:start], full[end:]


def prepare(t, model):
    """Construct exact-length inputs with stable English text and three sentinel positions."""
    tag, codes = recipe(t)

    def encode(text):
        return post("/tokenize", dict(model=model, prompt=text, add_special_tokens=False))

    opening, closing = framing(model)
    prefix = opening + encode(tag + "\nReview the following service log.\n")
    body = encode("".join(f"Node {i} completed {i*7+3} jobs. Check latency and retry counts.\n"
                          for i in range(128)))
    if t["kind"] == "fixed":
        tail = encode("\nWrite a detailed performance analysis with examples and improvements.\n")
        markers = []
    else:
        tail = encode("\nReturn all three audit numbers in order, separated by spaces.\n")
        markers = [encode(f"\nAudit number {i+1} is {c}.\n") for i, c in enumerate(codes)]
    tail += closing
    size = t["input"] - len(prefix) - len(tail)
    require(size > 0, "input too short")
    tokens = prefix + (body * (size // len(body) + 1))[:size] + tail
    for marker, at in zip(markers, (10, 50, 90)):
        pos = len(prefix) + size * at // 100
        tokens[pos:pos+len(marker)] = marker
    require(len(tokens) == t["input"], "input length")
    return tokens


def parse_stream(response, model, clock=time.monotonic_ns):
    """Retain content and usage only. Never persist HTTP errors or arbitrary SSE fields."""
    events = []
    for raw in response:
        line = raw.strip()
        if not line or line.startswith(b":"):
            continue
        require(line.startswith(b"data:"), "invalid SSE")
        payload = line[5:].strip()
        stamp = clock()
        if payload == b"[DONE]":
            return events + [[stamp, "done", None]]
        packet = json.loads(payload)
        require(packet.get("model") == model, "wrong served model")
        choices = packet["choices"]
        require(isinstance(choices, list) and len(choices) <= 1, "choice count")
        if choices:
            choice = choices[0]
            require(choice["index"] == 0, "choice index")
            if choice.get("text"):
                events.append([stamp, "text", choice["text"]])
            if choice.get("finish_reason") is not None:
                events.append([stamp, "finish", choice["finish_reason"]])
        if packet.get("usage") is not None:
            u = packet["usage"]
            events.append([stamp, "usage", [u["prompt_tokens"], u["completion_tokens"],
                           u["prompt_tokens_details"]["cached_tokens"]]])
    raise ValueError("truncated SSE")


def extract(events):
    require(events and events[-1][1] == "done", "missing terminal marker")
    require([k for _, k, _ in events if k != "text"] == ["finish", "usage", "done"],
            "terminal event inventory")
    require([k for _, k, _ in events[-3:]] == ["finish", "usage", "done"], "late content")
    require(all(type(x[0]) is int for x in events)
            and all(a[0] <= b[0] for a, b in zip(events, events[1:])), "timestamp order")
    text = events[:-3]
    require(text and all(isinstance(x[2], str) and x[2] for x in text), "no visible text")
    return text, events[-3][2], events[-2][2]


def row(t, event, origin):
    require(event["trial"] == t["trial"] and event["prompt_sha"] ==
            digest(canonical([t, event["ids_sha"]])), "wrong prompt")
    events = event["events"]
    chunks, finish, (n, count, cached) = extract(events)
    require(n == t["input"], "input usage")
    content = "".join(x[2] for x in chunks)
    success = t["kind"] != "fixed" and re.findall(r"\d+", content) == recipe(t)[1]
    require(event["dispatch"] < chunks[0][0], "dispatch order")
    return dict(t, prompt_sha=event["prompt_sha"], ids_sha=event["ids_sha"], cached=cached,
                output=count, dispatch_ns=event["dispatch"]-origin, first_ns=chunks[0][0]-origin,
                last_ns=chunks[-1][0]-origin, end_ns=events[-1][0]-origin,
                finish=finish, retrieved=int(success))


def simulate(t):
    """Exercise the production SSE parser using deterministic, visibly synthetic events."""
    tag, codes = recipe(t)
    start = 10**9 + t["lane"] * 10000
    times = [start+1000000, start+2000000, start+3000000, start+3100000, start+3200000]
    raw = []
    for word, reason in [(" ".join(codes), None), (" ", None), ("", "length")]:
        raw.append(dict(choices=[dict(index=0, text=word, finish_reason=reason)]))
    cached = 0 if t["cache"] == "cold" else t["input"] - 128
    raw.append(dict(choices=[], usage=dict(prompt_tokens=t["input"], completion_tokens=t["budget"],
               prompt_tokens_details=dict(cached_tokens=cached))))
    lines = [b"data: " + canonical(dict(pkt, model="fixture")) for pkt in raw]
    events = parse_stream(lines + [b"data: [DONE]"], "fixture", iter(times).__next__)
    ids_sha = digest(("fixture" + tag).encode())
    return dict(trial=t["trial"], prompt_sha=digest(canonical([t, ids_sha])), ids_sha=ids_sha,
                dispatch=start, events=events)


def measure(batch, model):
    jobs = []
    for t in batch:
        tokens = prepare(t, model)
        body = dict(model=model, prompt=tokens, max_tokens=t["budget"], temperature=0,
                    seed=t["seed"], stream=True, stream_options=dict(include_usage=True),
                    ignore_eos=t["kind"] == "fixed")
        if t["cache"] == "warm":
            _, _, usage = extract(post("/v1/completions", dict(body, max_tokens=1)))
            require(usage[:2] == [t["input"], 1], "warm priming failed")
        jobs.append((t, body, digest(canonical(tokens))))
    barrier = threading.Barrier(len(jobs), timeout=30)

    def one(job):
        t, body, ids_sha = job
        barrier.wait()
        start = time.monotonic_ns()
        return dict(trial=t["trial"], prompt_sha=digest(canonical([t, ids_sha])), ids_sha=ids_sha,
                    dispatch=start, events=post("/v1/completions", body))
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        return list(pool.map(one, jobs))


def decode(batch, events):
    require(len(events) == len(batch), "wrong burst width")
    origin = min(e["dispatch"] for e in events)
    return [row(t, e, origin) for t, e in zip(batch, events)]


def snapshot(root):
    files = {}
    for path in sorted(root.iterdir()):
        require(path.is_file() and not path.is_symlink(), "nonregular private entry")
        if path.name != "manifest.json":
            files[path.name] = digest(path.read_bytes())
    return files


def private(root):
    require(not root.is_symlink() and snapshot(root) == read(root/"manifest.json"),
            "private evidence changed")
    meta = read(root/"study.json")
    info = read(root/"observations.json")
    require(meta == metadata(info, meta["source"]), "source or binding changed")
    allowed = {"observations.json", "study.json", ".lock"}
    rows = []
    for i, batch in enumerate(rp.schedule(meta["seed"], meta["mode"])):
        allowed.update((f"start-{i:03}.json", f"block-{i:03}.json"))
        start = read(root/f"start-{i:03}.json")
        require(start["trials"] == batch and start["block"] == i, "dispatch mismatch")
        record = read(root/f"block-{i:03}.json")
        require(record["block"] == i and record["binding"] == digest(canonical(meta)), "block identity")
        rows.extend(decode(batch, record["events"]))
    require(set(read(root/"manifest.json")) == allowed, "unaccounted attempt")
    rp.validate(meta, rows)
    return meta, rows


def capture(root, info, source, model=None, stop_after=None):
    meta = metadata(info, source)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    require(not root.is_symlink() and not root.stat().st_mode & 0o077, "private directory required")
    require(not any(p.is_symlink() or not p.is_file() for p in root.iterdir()), "unsafe run entry")
    require(not any(root.iterdir()) or (root/".lock").exists(), "unrelated directory")
    with (root/".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for file, value in [("observations.json", info), ("study.json", meta)]:
            if not (root/file).exists():
                put(root/file, canonical(value))
            require((root/file).read_bytes() == canonical(value), "run identity changed")
        if (root/"manifest.json").exists():
            return private(root)
        rows = []
        for i, batch in enumerate(rp.schedule(info["seed"], info["mode"])):
            target = root/f"block-{i:03}.json"
            require(not (root/f"failed-{i:03}.json").exists(), "unresolved attempt failure")
            if target.exists():
                block = read(target)
                require(block["block"] == i and block["binding"] == digest(canonical(meta)),
                        "wrong resumed block")
                require(read(root/f"start-{i:03}.json")["trials"] == batch, "changed schedule")
                resumed = decode(batch, block["events"])
                rp.validate_batch(batch, resumed)
                rows.extend(resumed)
                continue
            # An interrupted in-flight burst may already have populated the cache.
            # Do not silently repeat it. Preserve the attempt and require reconciliation.
            start = root/f"start-{i:03}.json"
            require(not start.exists(), "orphaned dispatch, reconcile before replay")
            put(start, canonical({"block": i, "trials": batch, "started_ns": time.time_ns()}))
            try:
                events = ([simulate(t) for t in batch] if source == "fixture"
                          else measure(batch, model))
                block = dict(binding=digest(canonical(meta)), block=i, events=events)
                put(target, canonical(block))
                completed = decode(batch, events)
                rp.validate_batch(batch, completed)
                rows.extend(completed)
            except Exception as exc:
                put(root/f"failed-{i:03}.json", canonical({"error": type(exc).__name__}))
                raise
            if stop_after == i + 1:
                raise InterruptedError("fixture interruption")
        rp.validate(meta, rows)
        rp.summarize(rows)
        put(root/"manifest.json", canonical(snapshot(root)))
        return private(root)


def separate(destination, *sources):
    target = destination.resolve()
    for source in sources:
        path = source.resolve()
        require(not target.is_relative_to(path) and not path.is_relative_to(target),
                "overlapping evidence paths")


def export(root, dest):
    separate(dest, root)
    meta, rows = private(root)
    blobs = rp.package(meta, rows)
    dest.mkdir(mode=0o700, parents=True)
    for name, data in blobs.items():
        put(dest/name, data)
    return rp.verify(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("template", help="print an incomplete operator observation form")
    fixture = sub.add_parser("fixture")
    fixture.add_argument("root", type=Path)
    fixture.add_argument("--arm", choices=rp.VARIANTS, default="A0")
    fixture.add_argument("--mode", choices=["screen", "full"], default="full")
    fixture.add_argument("--window", default="fixture")
    fixture.add_argument("--seed", type=int, default=1214)
    fixture.add_argument("--interrupt-after", type=int)
    live = sub.add_parser("capture", help="real requests only to loopback port 31001")
    live.add_argument("root", type=Path)
    live.add_argument("--observations", type=Path, required=True)
    live.add_argument("--model", required=True)
    live.add_argument("--live", action="store_true", required=True)
    pack = sub.add_parser("export")
    pack.add_argument("root", type=Path)
    pack.add_argument("dest", type=Path)
    for action in ("verify", "reproduce"):
        check = sub.add_parser(action)
        check.add_argument("root", type=Path)
    sub.add_parser("compare").add_argument("paths", nargs=3, type=Path)
    bundle = sub.add_parser("bundle")
    bundle.add_argument("dest", type=Path)
    bundle.add_argument("paths", nargs=3, type=Path)
    sub.add_parser("check-bundle").add_argument("root", type=Path)
    args = p.parse_args()
    os.umask(0o077)
    try:
        if args.command == "template":
            result = template()
        elif args.command == "bundle":
            result = rp.bundle(args.dest, args.paths)
        elif args.command == "check-bundle":
            result = rp.verify_bundle(args.root)
        elif args.command == "compare":
            result = rp.compare(args.paths)
        else:
            if args.command == "fixture":
                info = fixture_info(args.window, args.arm, args.mode, args.seed)
                meta, rows = capture(args.root, info, "fixture", stop_after=args.interrupt_after)
            elif args.command == "capture":
                info = read(args.observations)
                require(info["served_model"] == args.model and info["worker"] != "synthetic"
                        and args.model != "fixture" and info["effective_flags"][:1] != ["fixture"],
                        "worker/model mismatch")
                meta, rows = capture(args.root, info, "live", args.model)
            elif args.command == "export":
                meta, rows = export(args.root, args.dest)
            else:
                meta, rows = rp.verify(args.root)
            result = dict(source=meta["source"], arm=meta["arm"], trials=len(rows),
                          schedule_sha=meta["schedule_sha"], verdict="descriptive-only")
            if args.command == "reproduce":
                result["summary"] = rp.summarize(rows)
        print(canonical(result).decode().rstrip())
    except Exception as exc:
        # Never echo HTTP responses, raw prompt content, model IDs or caller paths.
        print(f"{args.command} failed: {type(exc).__name__}", file=sys.stderr)
        return 1
    return 0
