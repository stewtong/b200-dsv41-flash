"""Render the tested cache variant from the repository's pinned baseline. No Docker calls."""

import argparse
from pathlib import Path
import shlex
import subprocess
import sys

from replay1214 import CONTROL_SHA, IMAGE, canonical, digest, require, validate_profile

HERE = Path(__file__).resolve().parent
PRIVATE_LAYOUT = HERE.name == "single-stream-1214"
FLAG = "--no-swa-bounded-replay"


def variant(command):
    require(
        command[:3] == ["docker", "run", "-d"] and command.count(IMAGE) == 1,
        "expected the pinned Docker image",
    )
    start = command.index(IMAGE) + 1
    args = command[start:]
    require(digest(canonical(args)) == CONTROL_SHA, "expected the complete profile C arguments")
    validate_profile(dict(source="live", arm="W1", profile_sha=digest(canonical(args + [FLAG]))))
    out = list(command)
    if PRIVATE_LAYOUT:
        # Keep the original container name and ownership label available for rollback.
        for name in ("dsv41-1214-c-1", "run_id=dsv41-1214-c-1"):
            require(out.count(name) == 1, "unexpected control name or run ID")
            out[out.index(name)] = name.replace("-c-1", "-w1-1")
    return out + [FLAG]


def render(weights, cache, cpus, devices):
    if PRIVATE_LAYOUT:
        require(devices == "4,5,6,7", "the deployment recipe targets replica 1")
        renderer = HERE.parents[1] / "render.py"
        args = [
            renderer,
            "C",
            "1",
            "--weights-root",
            weights,
            "--cache-root",
            cache,
            "--cpus",
            cpus,
            "--port",
            "31001",
        ]
    else:
        args = [
            HERE / "launch_1214.py",
            "--weights",
            weights,
            "--cache",
            cache,
            "--cpus",
            cpus,
            "--devices",
            devices,
        ]
    result = subprocess.check_output([sys.executable, "-EsB", *args], text=True, timeout=20)
    return variant(shlex.split(result))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    meaning = (
        "parent directory for the deployment recipe" if PRIVATE_LAYOUT else "exact mount directory"
    )
    parser.add_argument("--weights", type=Path, required=True, help=meaning)
    parser.add_argument("--cache", type=Path, required=True, help=meaning)
    parser.add_argument("--cpus", required=True)
    parser.add_argument("--devices", required=True)
    try:
        print(shlex.join(render(**vars(parser.parse_args()))))
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.error("render failed (" + type(exc).__name__ + ")")
