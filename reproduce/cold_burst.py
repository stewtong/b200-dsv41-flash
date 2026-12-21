"""Cold Chat Completions bursts. Save timing and usage only."""
import argparse
import concurrent.futures
import csv
import hashlib
import http.client
import json
import os
import random
import threading
import time
import uuid
from urllib.parse import urlsplit

WORDS = "blue red cat dog apple bird green stone snow sky cloud day night water wood light".split()
FIELDS = ("burst width position dispatch first last end input tokens cached finish "
          "status error prompt_sha256").split()


def encode(obj):
    return json.dumps(obj, separators=(",", ":")).encode()


def connect(base):
    url = urlsplit(base)
    if url.scheme not in ("http", "https") or url.username or url.password or url.query or url.fragment:
        raise ValueError("Expected a server root")
    cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
    return cls(url.hostname, url.port, timeout=150), url.path.rstrip("/")


def headers():
    result = {"Content-Type": "application/json"}
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        result["Authorization"] = "Bearer " + key
    return result


def count_tokens(base, fields):
    conn, prefix = connect(base)
    try:
        conn.request("POST", prefix + "/tokenize", encode(fields), headers())
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError("Token counting unavailable")
        return int(json.load(response)["count"])
    finally:
        conn.close()


def prepare(model, seed, target, budget, count):
    rng = random.Random(seed)
    words = rng.choices(WORDS, k=target)
    n = target - 80
    for _ in range(8):
        text = (f"Record {seed}. " + " ".join(words[:n]) +
                "\nList the positive integers in order starting at one. Continue until stopped.")
        fields = dict(model=model, messages=[dict(role="user", content=text)],
                      chat_template_kwargs=dict(thinking=False), add_generation_prompt=True)
        delta = target - count(fields)
        if delta == 0:
            return dict(fields, stream=True, stream_options=dict(include_usage=True),
                        temperature=0, seed=seed, ignore_eos=True, max_tokens=budget)
        n += delta
        if not 0 < n <= len(words):
            break
    raise ValueError("Could not match the rendered input length")


def consume(response, row, clock):
    for line in response:
        if not line.startswith(b"data:"):
            continue
        now = clock()
        raw = line[5:].strip()
        if raw == b"[DONE]":
            row["end"] = now
            return
        event = json.loads(raw)
        if event.get("error"):
            raise RuntimeError("Stream error")
        usage = event.get("usage")
        if usage:
            row.update(input=usage.get("prompt_tokens"), tokens=usage.get("completion_tokens"),
                       cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"))
        for choice in event.get("choices", []):
            if (choice.get("delta") or {}).get("content"):
                row.setdefault("first", now)
                row["last"] = now
            if choice.get("finish_reason"):
                row["finish"] = choice["finish_reason"]
    raise EOFError("Missing stream terminal")


def burst(base, name, bodies, sessions):
    barrier = threading.Barrier(len(bodies), timeout=20)
    origin = time.monotonic()

    def clock():
        return time.monotonic() - origin

    def send(i):
        conn, prefix = connect(base)
        row = dict(burst=name, position=i, width=len(bodies), error="")
        try:
            payload = encode(bodies[i])
            row["prompt_sha256"] = hashlib.sha256(encode(bodies[i]["messages"])).hexdigest()
            hdr = headers()
            hdr["X-Session-Id"] = sessions[i]
            barrier.wait()
            row["dispatch"] = clock()
            conn.request("POST", prefix + "/v1/chat/completions", payload, hdr)
            response = conn.getresponse()
            row["status"] = response.status
            if response.status != 200:
                raise RuntimeError("HTTP failure")
            consume(response, row, clock)
            if ("first" not in row or not row.get("finish") or not row.get("tokens")
                    or not row.get("input")):
                row["error"] = "incomplete"
            elif row["tokens"] != bodies[i]["max_tokens"]:
                row["error"] = "short_output"
        except Exception as exc:
            row["error"] = type(exc).__name__
        finally:
            row.setdefault("end", clock())
            conn.close()
        return row

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(bodies)) as pool:
        return list(pool.map(send, range(len(bodies))))


def schedule(blocks):
    yield "warm", 8
    for b in range(blocks):
        for width in ((1, 8) if b % 2 == 0 else (8, 1)):
            yield f"b{b+1}-c{width}", width


def run(args, measure=burst):
    failed = False
    with open(args.out, "x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for j, (name, width) in enumerate(schedule(args.blocks)):
            bodies = [prepare(args.model, args.seed + j * 10 + i, args.input,
                              32 if name == "warm" else args.output,
                              lambda fields: count_tokens(args.base, fields))
                      for i in range(width)]
            sessions = [uuid.uuid4().hex for _ in bodies]
            rows = measure(args.base, name, bodies, sessions)
            for row in rows:
                if not row["error"] and row["input"] != args.input:
                    row["error"] = "length_mismatch"
            writer.writerows(rows)
            stream.flush()
            errors = sum(bool(r["error"]) for r in rows)
            print(name, len(rows), "errors", errors, flush=True)
            failed |= bool(errors)
            if errors == width:
                break
    return int(failed)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="Server root without /v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--blocks", type=int, default=6)
    parser.add_argument("--input", type=int, default=65536)
    parser.add_argument("--output", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=12142026)
    args = parser.parse_args()
    if min(args.blocks, args.output) < 1 or args.input < 128:
        parser.error("Use positive counts and at least 128 input tokens")
    return args


if __name__ == "__main__":
    try:
        raise SystemExit(run(arguments()))
    except Exception as exc:
        raise SystemExit("Capture failed: " + type(exc).__name__) from None
