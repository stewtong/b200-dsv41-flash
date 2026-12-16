"""Four unscored loopback requests on an already isolated engine, or local fixtures."""

import argparse
from itertools import islice
import json

import million1214 as supplement
import record1214 as rec
import replay1214 as rp


def pilot(seed, model=None):
    jobs = list(islice(rp.schedule(seed, "full"), 3))
    inputs = [batch[0]["input"] for batch in jobs]
    rp.require(inputs == [1024032, 1048448, 8000] and all(len(b) == 1 for b in jobs), "schedule")
    if model is not None:
        rp.require(model == "/model", "unexpected model")
        rp.require(sum(map(len, rec.framing(model))) == 4, "Fast framing")
    outputs = []
    for batch in jobs:
        events = rec.measure(batch, model) if model is not None else [rec.simulate(batch[0])]
        rows = rec.decode(batch, events)
        rp.validate_batch(batch, rows)
        outputs.append(rows[0]["output"])
    extra = supplement.schedule(seed)[0]
    event = supplement.request(extra, model) if model is not None else rec.simulate(extra)
    row = supplement.decode(extra, event)
    rp.validate_batch([extra], [{key: row[key] for key in rp.FIELDS}])
    rp.require(row["first_line_ok"], "long retrieval")
    return dict(
        source="fixture" if model is None else "live",
        inputs=inputs + [extra["input"]],
        outputs=outputs + [row["output"]],
        seed=seed,
        scored=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fixture", action="store_true")
    mode.add_argument("--live", action="store_true", help="Use isolated port 31001 with /model")
    args = parser.parse_args()
    print(json.dumps(pilot(args.seed, "/model" if args.live else None), sort_keys=True))
