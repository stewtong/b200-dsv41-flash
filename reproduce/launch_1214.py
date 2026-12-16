"""Render a pinned, private 1214 TP4 launch command. Never invoke Docker."""
import argparse
import json
from pathlib import Path
import re
import shlex

from replay1214 import IMAGE, REVISION, require


def render(weights, cache, cpus, devices, resident=False):
    profile = json.loads((Path(__file__).resolve().parents[1] /
                          "configs/1214/baseline.json").read_bytes())
    require(profile["image"] == IMAGE and profile["revision"] == REVISION, "unexpected pins")
    if resident:
        index = profile["args"].index("--engram-config") + 1
        require(json.loads(profile["args"][index]) == {"cpu_offload": True}, "baseline changed")
        profile["args"][index] = '{"cpu_offload":false}'
    for path in (weights, cache):
        require(path.is_absolute() and ".." not in path.parts and "," not in str(path)
                and str(path).isprintable(), "use separate absolute mount paths")
    # Collapse the POSIX double-slash spelling too. Reject symlink aliases before rendering.
    weights, cache = (Path("/" + str(p).lstrip("/")).resolve() for p in (weights, cache))
    require(all("," not in str(p) and str(p).isprintable() for p in (weights, cache)),
            "invalid resolved mount")
    require(weights != cache and cache not in weights.parents and weights not in cache.parents,
            "overlapping mounts")
    require(re.fullmatch(r"[0-9]+(?:-[0-9]+)?(?:,[0-9]+(?:-[0-9]+)?)*", cpus), "CPU list")
    require(re.fullmatch(r"[0-9]+(?:,[0-9]+){3}", devices)
            and len(set(map(int, devices.split(",")))) == 4, "four distinct devices")
    return ["docker", "run", "-d", "--restart", "no", "--cpuset-cpus", cpus,
            "--gpus", f'"device={devices}"', "--ipc=host", "--entrypoint", "vllm",
            "-p", "127.0.0.1:31001:8000", "--mount", f"type=bind,src={weights},dst=/model,readonly",
            "--mount", f"type=bind,src={cache},dst=/root/.cache/vllm",
            "-e", "VLLM_ENGINE_READY_TIMEOUT_S=3600", "-e", "VLLM_USE_V2_MODEL_RUNNER=1",
            "-e", "VLLM_USE_RUST_FRONTEND=0", "-e", "VLLM_ENABLE_RESPONSES_API_STORE=1",
            IMAGE, *profile["args"]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--cpus", required=True)
    parser.add_argument("--devices", required=True)
    parser.add_argument("--resident", action="store_true", help="render the experimental Engram variant")
    print(shlex.join(render(**vars(parser.parse_args()))))
