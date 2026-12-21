"""Check the recorded schedule and prompt seeds before comparing new burst logs."""
import argparse
import json
from pathlib import Path

import adaptive_burst
import adaptive_score


CONFIG = Path(__file__).resolve().parents[1] / "configs/1214/adaptive-burst.json"


def paired(files):
    cfg = json.loads(CONFIG.read_text())
    bursts = []
    for arm, path in zip(("A0", "B", "A1"), files, strict=True):
        schedule = adaptive_burst.schedule(cfg)
        with path.open() as source:
            for (repeat, width), line in zip(schedule, source, strict=True):
                burst = json.loads(line)
                if (burst["arm"], burst["repeat"], burst["width"]) != (arm, repeat, width):
                    raise ValueError(f"{arm}: unexpected burst order or width")
                start = cfg["seed"] + 100000 * repeat + 100 * width
                expected = [(i, start + i) for i in range(width)]
                actual = [(r["position"], r.get("seed")) for r in burst["rows"]]
                if actual != expected:
                    raise ValueError(f"{arm}: prompt mismatch at repeat {repeat}, width {width}")
                if repeat == 0 and not adaptive_score.summarize(burst)["valid"]:
                    raise ValueError(f"{arm}: invalid warm-up")
                bursts.append(burst)
    return adaptive_score.study(bursts)[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs=3, type=Path, metavar="LOG")
    print(json.dumps(paired(parser.parse_args().files), indent=2, allow_nan=False))
