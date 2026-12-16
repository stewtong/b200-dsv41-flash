"""Reproduce the two uninstrumented controls around one profiling window."""

import argparse
import json
from pathlib import Path
from statistics import median
import replay1214 as rp
import million1214 as long
from replay1214 import canonical, digest, read, require

ARMS = ("A0", "A1")
PRIMARY = (
    ("64000-2048-cold-c1", "first_ms"),
    ("64000-2048-cold-c1", "decode_tps"),
    ("64000-2048-cold-c1", "output_tps"),
    ("192000-512-warm-c1", "first_ms"),
)
BURSTS = tuple(
    (f"64000-{budget}-{cache}-c{width}", "output_tps")
    for width in (4, 8)
    for budget, cache in ((2048, "cold"), (512, "warm"))
)


def rebuild(rows, cell, metric):
    """Recount from raw relative timestamps independently of the stored summaries."""
    length, budget, cache, width = cell.split("-")
    width = int(width[1:])
    values = []
    for i in range(10):
        burst = [
            r
            for r in rows
            if r["kind"] == "fixed"
            and (r["input"], r["budget"], r["cache"], r["concurrency"], r["repeat"])
            == (int(length), int(budget), cache, width, i)
        ]
        require(len(burst) == width and min(r["dispatch_ns"] for r in burst) == 0, "invalid burst")
        if metric == "output_tps":
            value = sum(r["output"] for r in burst) * 1e9 / max(r["end_ns"] for r in burst)
        elif metric == "first_ms":
            value = median((r["first_ns"] - r["dispatch_ns"]) / 1e6 for r in burst)
        else:
            require(metric == "decode_tps", "unknown metric")
            value = median((r["output"] - 1) * 1e9 / (r["last_ns"] - r["first_ns"]) for r in burst)
        values.append(value)
    return values


def compare(root, manifests):
    require(
        set(manifests) == set(ARMS)
        and all(rp.is_hash(k) for k in manifests.values())
        and len(set(manifests.values())) == 2,
        "two original manifest digests required",
    )
    meta, series, rows = {}, {}, {}
    for arm in ARMS:
        core, extra = root / "core" / arm, root / "long" / arm
        m, base = rp.verify(core)
        ext = long.verify(core, extra, manifests[arm])["rows"]
        require(
            m["arm"] == arm
            and m["mode"] == "full"
            and len(base) == 323
            and len(ext) == 10
            and sum(r["cache"] == "warm" for r in base) == 150
            and all(r["first_line_ok"] is True for r in ext),
            "incomplete control",
        )
        require(
            m["source"] == "fixture"
            or (m["source"] == "live" and m["profile_sha"] == rp.CONTROL_SHA),
            "control profile",
        )
        meta[arm] = m
        rows[arm] = base + ext
        reported = read(core / "summary.json")
        series[arm] = {}
        for cell, metric in PRIMARY + BURSTS:
            values = rebuild(base, cell, metric)
            expected = reported[cell][metric]["values"]
            require(
                len(expected) == 10
                and all(
                    abs(v - e) <= 1e-9 * max(1, e) for v, e in zip(values, expected, strict=True)
                ),
                "timestamp recount",
            )
            series[arm][cell + "/" + metric] = dict(median=median(values), values=values)
    left, right = meta["A0"], meta["A1"]
    for key in (
        "source",
        "window_sha",
        "schedule_sha",
        "profile_sha",
        "recorder_sha",
        "seed",
        "revision",
        "image",
        "mode",
    ):
        require(left[key] == right[key], "unmatched " + key)
    for a, b in zip(rows["A0"], rows["A1"], strict=True):
        for key in ("trial", "prompt_sha", "ids_sha", "cached"):
            require(a[key] == b[key], "unmatched " + key)
    pct = {k: 100 * (series["A1"][k]["median"] / v["median"] - 1) for k, v in series["A0"].items()}
    failed = sorted(k for k, v in pct.items() if abs(v) > 5.00000001)
    if left["source"] == "live" and not all(
        all(v["qualifications"].values()) for v in meta.values()
    ):
        failed.append("qualification")
    return dict(
        source=left["source"],
        observations=666,
        scheduled_primes=300,
        measurements=series,
        drift_percent=pct,
        failures=failed,
        outcome="fixture-only"
        if left["source"] == "fixture"
        else "inconclusive"
        if failed
        else "controls-stable",
    )


def verify(root, expected):
    require(
        root.is_dir() and not root.is_symlink() and rp.is_hash(expected), "directory or review pin"
    )
    require(
        all(not f.is_symlink() and (f.is_file() or f.is_dir()) for f in root.rglob("*")),
        "unsafe package",
    )
    files = rp.bundle_files(root)
    require(
        (root / "SHA256SUMS").read_bytes() == files and digest(files) == expected,
        "unreviewed package",
    )
    inventory = {"core", "long", "manifests.json", "controls.json", "SHA256SUMS"}
    if root.name == "1214-profile-controls" or (root / "diagnostics.json").exists():
        from trace_summary1214 import summarize

        inventory.add("diagnostics.json")
        path = root / "diagnostics.json"
        rows = read(path)["observations"]
        require(
            path.read_bytes() == canonical(dict(observations=rows, summary=summarize(rows))),
            "invalid trace summary",
        )
    require(
        {p.name for p in root.iterdir()} == inventory
        and all({p.name for p in (root / k).iterdir()} == set(ARMS) for k in ("core", "long")),
        "unexpected control inventory",
    )
    manifests = read(root / "manifests.json")
    require(
        (root / "manifests.json").read_bytes() == canonical(manifests), "manifest serialization"
    )
    result = compare(root, manifests)
    require(
        result["source"] == "live" and (root / "controls.json").read_bytes() == canonical(result),
        "recorded live control results required",
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--sha256", required=True, help="reviewed SHA256SUMS digest")
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.root, args.sha256), sort_keys=True, allow_nan=False))
    except (
        OSError,
        KeyError,
        ValueError,
        TypeError,
        ArithmeticError,
        AttributeError,
        IndexError,
    ) as exc:
        parser.error("verification failed (" + type(exc).__name__ + ")")
