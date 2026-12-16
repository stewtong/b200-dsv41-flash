"""Verify a matched three-arm prefix-cache experiment. Never alter a running engine."""

import argparse
import json
from pathlib import Path
from statistics import median

import million1214 as million
import replay1214 as rp
from profile_controls1214 import PRIMARY, BURSTS, rebuild
from replay1214 import canonical, digest, read, require

ARMS = ("A0", "W1", "A1")
SHORT = "192000-512-warm-c1/first_ms"


def compare(root, manifests):
    require(
        set(manifests) == set(ARMS)
        and len(set(manifests.values())) == 3
        and all(rp.is_hash(v) for v in manifests.values()),
        "expected three core manifests",
    )
    meta, events, values = {}, {}, {}
    for arm in ARMS:
        core = root / "core" / arm
        m, rows = rp.verify(core)
        ext = million.verify(core, root / "long" / arm, manifests[arm])["rows"]
        require(
            m["source"] == "live"
            and m["mode"] == "full"
            and m["arm"] == arm
            and len(rows) == 323
            and sum(r["cache"] == "warm" for r in rows) == 150
            and len(ext) == 10
            and all(r["first_line_ok"] is True for r in ext),
            "arm identity or coverage",
        )
        meta[arm] = m
        events[arm] = rows + ext
        values[arm] = {}
        for cell, metric in PRIMARY + BURSTS:
            vs = rebuild(rows, cell, metric)
            values[arm][cell + "/" + metric] = dict(
                median=median(vs), minimum=min(vs), maximum=max(vs), bursts=vs
            )
    for name in (
        "source",
        "mode",
        "window_sha",
        "schedule_sha",
        "seed",
        "revision",
        "image",
        "recorder_sha",
    ):
        require(len({m[name] for m in meta.values()}) == 1, "mismatched " + name)
    for group in zip(*events.values(), strict=True):
        for key in ("trial", "prompt_sha", "ids_sha", "cached"):
            require(len({r[key] for r in group}) == 1, "unpaired " + key)
    reference = rp.compare([root / "core" / arm for arm in ARMS])
    drift, regressions, targets = [], [], []
    change = {}
    gains = reference["changes_percent_positive_better"]
    for key in values["W1"]:
        a, b, z = [values[arm][key]["median"] for arm in ARMS]
        sign = -1 if key.endswith("/first_ms") else 1
        primary = "-c1/" in key
        gain = [sign * 100 * (b / base - 1) for base in (a, z)]
        require(
            all(abs(x - y) < 1e-8 for x, y in zip(gain, gains[key]["median_changes"], strict=True)),
            "disagreement with timestamp recount",
        )
        ctl = 100 * (z / a - 1)
        change[key] = dict(
            control_drift_pct=ctl, improvement_pct=gain, paired_pct=gains[key]["paired_medians"]
        )
        if abs(ctl) > 5.00000001:
            drift.append(key)
        if min(gain) < (-5 if primary else -10) - 1e-8:
            regressions.append(key)
        if primary and min(gain) >= (15 if key.startswith("64000-") and sign < 0 else 10) - 1e-8:
            targets.append(key)
    ok = all(all(m["qualifications"].values()) for m in meta.values())
    outcome = (
        "inconclusive"
        if drift or not ok
        else "eligible-for-review"
        if targets and not regressions
        else "retain-control"
    )
    require(
        all(
            sorted(reference[key]) == sorted(lst)
            for key, lst in (("targets", targets), ("regressions", regressions), ("drift", drift))
        )
        and reference["outcome"] == outcome,
        "independent verdict",
    )
    return dict(
        arms=list(ARMS),
        observations=999,
        scheduled_primes=450,
        measurements=values,
        changes=change,
        drift=sorted(drift),
        regressions=sorted(regressions),
        qualified=ok,
        targets=sorted(targets),
        warm_target_met=SHORT in targets,
        outcome=outcome,
    )


def verify(root, pin):
    require(
        root.is_dir()
        and not root.is_symlink()
        and rp.is_hash(pin)
        and all(not p.is_symlink() and (p.is_dir() or p.is_file()) for p in root.rglob("*")),
        "unsafe package",
    )
    require(
        {p.name for p in root.iterdir()}
        == {"core", "long", "manifests.json", "comparison.json", "SHA256SUMS"}
        and all({p.name for p in (root / k).iterdir()} == set(ARMS) for k in ("core", "long")),
        "unexpected inventory",
    )
    sums = rp.bundle_files(root)
    require(sums == (root / "SHA256SUMS").read_bytes() and digest(sums) == pin, "package hash")
    manifests = read(root / "manifests.json")
    require(canonical(manifests) == (root / "manifests.json").read_bytes(), "manifest encoding")
    result = compare(root, manifests)
    require(canonical(result) == (root / "comparison.json").read_bytes(), "comparison drift")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--sha256", required=True)
    a = p.parse_args()
    try:
        print(json.dumps(verify(a.root, a.sha256), sort_keys=True, allow_nan=False))
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        ArithmeticError,
        AttributeError,
        IndexError,
    ) as exc:
        p.error("verification failed (" + type(exc).__name__ + ")")
