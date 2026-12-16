"""Separate matched, fixed 1,024,000-token retrieval supplement. No service operations."""
from pathlib import Path
import argparse
import json
import os
import sys
import time
import record1214 as rec
import replay1214 as rp
from replay1214 import canonical, digest, put, read, require


def schedule(seed):
    seed = (seed + 1048576) % (2**31)
    return [dict(trial=f"long-{i:02}", seed=seed, input=1024000, budget=128,
                 cache="cold", concurrency=1, repeat=i, lane=0, kind="fixed")
            for i in range(10)]


def binding(meta, manifest):
    require(meta["mode"] == "full" and meta["arm"] in ("A0", "E1", "W1", "A1")
            and rp.is_hash(manifest), "wrong core")
    return dict(schema="long-retrieval-1214/v1", core=meta, manifest=manifest,
                generator=digest(Path(__file__).read_bytes()),
                schedule=digest(canonical(schedule(meta["seed"]))))


def request(t, model):
    tag, codes = rec.recipe(t)

    def encode(text):
        return rec.post("/tokenize", dict(model=model, prompt=text, add_special_tokens=False))

    opening, closing = rec.framing(model)
    head = opening + encode(tag + "\nRead this service log.\n")
    tail = encode("\nOn the first line output only the three six-digit audit numbers "
                  "in order separated by spaces. Then explain each finding on later lines.\n")
    filler = encode("".join(f"Worker {i} completed {i*3+1} requests.\n" for i in range(128)))
    tail += closing
    size = t["input"] - len(head) - len(tail)
    require(size > 10000, "prompt length")
    ids = head + (filler * (size // len(filler) + 1))[:size] + tail
    for i, (code, pos) in enumerate(zip(codes, (10, 50, 90)), 1):
        marker = encode(f"\nAudit number {i} is {code}.\n")
        j = len(head) + size * pos // 100
        ids[j:j+len(marker)] = marker
    require(len(ids) == t["input"] and len(set(codes)) == 3, "bad prompt")
    sha = digest(canonical(ids))
    body = dict(model=model, prompt=ids, seed=t["seed"], max_tokens=128,
                ignore_eos=True, temperature=0, stream=True, stream_options=dict(include_usage=True))
    start = time.monotonic_ns()
    events = rec.post("/v1/completions", body)
    return dict(trial=t["trial"], dispatch=start, ids_sha=sha, events=events,
                prompt_sha=digest(canonical([t, sha])))


def decode(t, event):
    r = rec.row(t, event, event["dispatch"])
    text = "".join(e[2] for e in event["events"] if e[1] == "text").strip()
    words = text.split()
    repeated = any(words[i:i+8] == words[i+8:i+16] for i in range(len(words)-15))
    return dict(r, first_line_ok=bool(text) and text.splitlines()[0].split() == rec.recipe(t)[1],
                repeated=repeated, exclusion="")


# Only these previously sealed payloads may use the original producer digest.
ARCHIVED_ROWS = {
    "da99eeb3e9828dbada87f481c271652f07f2623bcca857b1162b4a8832e54fc0",
    "8258a6d4f7fea562d6dc38204c0cddd0214f06f01458ac75fdaef09d5593f8ed",
    "80a81ad680cbc7c4269443fdd83814d9b41059eee0220f8904210fee1fff6e0e",
}


# Complete canonical rows, including the exact historical producer and manifest.
PROFILE_ARCHIVE = {
    "874c6d2b2dd4338a1080aa52f99a8da83037f8f39a9767931f612e15689fdf1a": "3e914ff13c519ce3168f38bfe2373f8e233bf952f6872cec9d517ea1554d57f6",
    "60520ed09f7c648e20d3628aa30adcdf1aaeb5eb390c44c1dae3282a76a89caf": "3e914ff13c519ce3168f38bfe2373f8e233bf952f6872cec9d517ea1554d57f6",
    "58c204a4c2567b5fa2411379099a9edbceebe8142d93f9cd5f60d411d5a2c24d": "3e914ff13c519ce3168f38bfe2373f8e233bf952f6872cec9d517ea1554d57f6",
    "85813e87ac3fde5d1c7a8bffd4b9e0280133e8c7efa2c64d22cc231fe430d95d": "4c1e4aeb8e24d824a8223d56db83bc07c05bb8f6562ba75c7d10c80790dab9d7",
    "c66107ab589423b17ac4fd46490b15ba472d854184ea4e7936555683c57bb1cc": "4c1e4aeb8e24d824a8223d56db83bc07c05bb8f6562ba75c7d10c80790dab9d7",
}


def package(meta, data):
    header, rows = data["binding"], data["rows"]
    expected = binding(meta, header["manifest"])
    if digest(canonical(data)) in ARCHIVED_ROWS:
        expected["generator"] = "0557f30c8c50fe7591083ce4eab0e7395cc2b1037e73ab2d3f683c46c6f3ec2b"
    elif digest(canonical(data)) in PROFILE_ARCHIVE:
        expected["generator"] = PROFILE_ARCHIVE[digest(canonical(data))]
    require(header == expected and set(data) == {"binding", "rows"},
            "supplement binding")
    require(len(rows) == 10 and len({r["ids_sha"] for r in rows}) == 10, "count or reuse")
    fixed = []
    for t, r in zip(schedule(meta["seed"]), rows, strict=True):
        require(set(r) == set(rp.FIELDS) | {"first_line_ok", "repeated", "exclusion"}
                and r["first_line_ok"] is True and type(r["repeated"]) is bool
                and r["exclusion"] == "", "retrieval or schema")
        fixed.append({k: r[k] for k in rp.FIELDS})
        rp.validate_batch([t], [fixed[-1]])
    summary = dict(metrics=rp.summarize(fixed), retrieved=len(rows),
                   repeated=sum(r["repeated"] for r in rows))
    blobs = {"rows.json": canonical(data), "summary.json": canonical(summary)}
    blobs["SHA256SUMS"] = "".join(f"{digest(v)}  {k}\n" for k, v in blobs.items()).encode()
    return blobs


def capture(core, raw, live):
    rec.separate(raw, core)
    meta, _ = rec.private(core)
    require(meta["source"] == ("live" if live else "fixture"), "wrong source")
    info = read(core/"observations.json")
    h = binding(meta, digest((core/"manifest.json").read_bytes()))
    raw.mkdir(mode=0o700)
    put(raw/"binding.json", canonical(h))
    for t in schedule(meta["seed"]):
        put(raw/(t["trial"]+".start"), canonical(t))
        event = request(t, info["served_model"]) if live else rec.simulate(t)
        put(raw/(t["trial"]+".json"), canonical(event))
        r = decode(t, event)
        rp.validate_batch([t], [{k: r[k] for k in rp.FIELDS}])
        require(r["first_line_ok"], "retrieval")
    put(raw/"manifest.json", canonical(rec.snapshot(raw)))


def export(core, raw, dest):
    rec.separate(dest, core, raw)
    meta, _ = rec.private(core)
    h = binding(meta, digest((core/"manifest.json").read_bytes()))
    tasks = schedule(meta["seed"])
    files = {"binding.json"} | {t["trial"]+suffix for t in tasks for suffix in (".start", ".json")}
    require(not raw.is_symlink() and read(raw/"binding.json") == h
            and set(rec.snapshot(raw)) == files and read(raw/"manifest.json") == rec.snapshot(raw),
            "supplement integrity")
    rows = []
    for t in tasks:
        require(read(raw/(t["trial"]+".start")) == t, "attempt")
        rows.append(decode(t, read(raw/(t["trial"]+".json"))))
    blobs = package(meta, dict(binding=h, rows=rows))
    dest.mkdir(mode=0o700)
    for k, v in blobs.items():
        put(dest/k, v)


def verify(core_package, dest, manifest):
    meta, _ = rp.verify(core_package)
    require(not dest.is_symlink() and all(p.is_file() and not p.is_symlink()
                                         for p in dest.iterdir()), "unsafe export")
    data = read(dest/"rows.json")
    require(data["binding"]["manifest"] == manifest, "wrong manifest")
    blobs = package(meta, data)
    require({p.name for p in dest.iterdir()} == set(blobs)
            and all((dest/k).read_bytes() == v for k, v in blobs.items()), "altered export")
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    subs = p.add_subparsers(dest="action", required=True)
    for name in ("capture", "fixture", "export", "verify", "reproduce"):
        sub = subs.add_parser(name)
        sub.add_argument("core", type=Path)
        sub.add_argument("directory", type=Path)
        if name == "export":
            sub.add_argument("dest", type=Path)
        if name == "capture":
            sub.add_argument("--live", action="store_true", required=True)
        if name in ("verify", "reproduce"):
            sub.add_argument("--manifest-sha", required=True)
    a = p.parse_args()
    os.umask(0o077)
    if a.action in ("fixture", "capture"):
        capture(a.core, a.directory, a.action == "capture")
    elif a.action == "export":
        export(a.core, a.directory, a.dest)
    else:
        data = verify(a.core, a.directory, a.manifest_sha)
        if a.action == "reproduce":
            sys.stdout.buffer.write(package(data["binding"]["core"], data)["summary.json"])
            return
    print(json.dumps(dict(action=a.action, trials=10)))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        sys.exit("Supplement failed: " + type(exc).__name__)
