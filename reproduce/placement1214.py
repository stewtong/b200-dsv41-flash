"""Paired cold bursts across two independently addressable chat replicas."""
import argparse
import concurrent.futures
import csv
import hashlib
import itertools
import random
import threading
import time
import uuid

import cold_burst as cb


def schedule(seed=20261221):
    """Use each arm order once, moving a nested subset of positions per block."""
    rng = random.Random(seed)
    orders = list(itertools.permutations((4, 5, 7)))
    rng.shuffle(orders)
    for block, order in enumerate(orders, 1):
        rank = list(range(8))
        rng.shuffle(rank)
        primary = (block - 1) % 2
        for size in order:
            targets = tuple(primary if r < size else 1 - primary for r in rank)
            yield block, size, targets


def send_group(bases, name, bodies, sessions, targets):
    """Each request starts from the same barrier regardless of destination."""
    gate = threading.Barrier(8, timeout=20)
    start = time.monotonic()

    def clock():
        return time.monotonic() - start

    def send(i):
        body = bodies[i]
        conn, prefix = cb.connect(bases[targets[i]])
        payload = cb.encode(body)
        headers = cb.headers()
        headers["X-Session-Id"] = sessions[i]
        row = dict(burst=name, position=i, width=8, assigned=targets[i], error="",
                   prompt_sha256=hashlib.sha256(cb.encode(body["messages"])).hexdigest(),
                   salt_sha256=hashlib.sha256(body["cache_salt"].encode()).hexdigest())
        try:
            gate.wait()
            row["dispatch"] = clock()
            conn.request("POST", prefix + "/v1/chat/completions", payload, headers)
            response = conn.getresponse()
            row["status"] = response.status
            if response.status != 200:
                raise RuntimeError("HTTP failure")
            cb.consume(response, row, clock)
            if ("first" not in row or row.get("finish") != "length"
                    or row.get("input") != 65536 or row.get("tokens") != body["max_tokens"]
                    or row.get("cached") != 0):
                row["error"] = "check_stream_or_cache"
        except Exception as exc:
            row["error"] = type(exc).__name__
        finally:
            row.setdefault("end", clock())
            conn.close()
        return row

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(send, range(8)))


def run(args, measure=send_group):
    if args.replicas[0].rstrip("/") == args.replicas[1].rstrip("/"):
        raise ValueError("Specify two distinct replica endpoints")
    with open(args.out, "x", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=cb.FIELDS + ["assigned", "salt_sha256"])
        writer.writeheader()
        previous = None
        failed = False
        for block, size, targets in itertools.chain([(0, 4, (0, 1)*4)], schedule(args.seed)):
            name = f"b{block}-{size}{8-size}" if block else "warm"
            if block != previous:
                # Only the prompt salt, session and placement change within a block.
                def count(fields):
                    return cb.count_tokens(args.replicas[0], fields)
                prompts = [cb.prepare(args.model, args.seed + 10 * block + i,
                                      65536, 1024 if block else 32, count) for i in range(8)]
                previous = block
            bodies = [dict(p, cache_salt=uuid.uuid4().hex) for p in prompts]
            rows = measure(args.replicas, name, bodies, [uuid.uuid4().hex for _ in bodies], targets)
            writer.writerows(rows)
            output.flush()
            errors = sum(bool(row["error"]) for row in rows)
            print(name, "errors", errors, flush=True)
            failed |= bool(errors)
            if errors == 8 or (not block and errors):
                break
    return int(failed)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicas", nargs=2, required=True, help="Replica roots without /v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--out", required=True)
    return parser.parse_args()


if __name__ == "__main__":
    try:
        raise SystemExit(run(arguments()))
    except Exception as exc:
        raise SystemExit(type(exc).__name__) from None
