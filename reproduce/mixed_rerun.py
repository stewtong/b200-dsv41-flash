"""Capture or score complete mixed-load reruns without changing the measured client."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mixed_load
import mixed_score


CONFIG = Path(__file__).resolve().parents[1] / "configs/1214/mixed-load.json"


def config_for(run_id):
    # Blocks 1..8 each have a million seed slots. Leave the original range unused.
    if not 1 <= run_id <= 900_000_000_000:
        raise ValueError("use a new positive run ID up to 900000000000")
    cfg = json.loads(CONFIG.read_text())
    cfg["prompt_seed"] += run_id * 10_000_000
    return cfg


def capture(folder, base, model, run_id):
    cfg = config_for(run_id)
    drained = []

    def observe(spec, epoch, event):
        if event == "drained":
            drained.append(spec)

    with TemporaryDirectory() as tmp:
        config = Path(tmp) / "config.json"
        config.write_text(json.dumps(cfg))
        args = argparse.Namespace(base=base, model=model, config=config, out=folder,
                                  block=1, window=1, deadline=float("inf"), check=False)
        mixed_load.run(args, observe)
    if drained != list(mixed_load.schedule(cfg)):
        raise ValueError("incomplete window sequence")
    # The client has closed the journal after all requests finished.
    digest = hashlib.sha256((folder / "requests.jsonl").read_bytes()).hexdigest()
    (folder / "complete.sha256").write_text(digest + "\n")


def check_windows(rows):
    cfg = json.loads(CONFIG.read_text())
    windows = defaultdict(list)
    for row in rows:
        windows[row["block"], row["window"]].append(row)
    for spec in mixed_load.schedule(cfg):
        group = windows.pop((spec["block"], spec["window"]), [])
        expected = set()
        for slot, (length, shared) in enumerate(spec["order"]):
            for user in range(spec["users"]):
                key = (slot * 4 + user, slot, length, shared)
                expected.add(("turn", *key, cfg["interactive_output"]))
                if shared:
                    expected.add(("prime", *key, 1))
        batch = set()
        for r in group:
            if (r["batch"], r["users"]) != (spec["batch"], spec["users"]):
                raise ValueError("wrong window assignment")
            if r["kind"] == "batch":
                if (not spec["batch"] or r["length"] != cfg["batch_input"]
                        or r["budget"] != cfg["batch_output"] or r["dispatch"] >= cfg["seconds"]
                        or r["index"] in batch):
                    raise ValueError("invalid batch request")
                batch.add(r["index"])
                continue
            key = tuple(r[k] for k in ("kind", "index", "slot", "length", "target", "budget"))
            if key not in expected:
                raise ValueError("unexpected request")
            expected.remove(key)
            if r["kind"] == "turn":
                if not cfg["offsets"][r["slot"]] <= r["dispatch"] < cfg["seconds"]:
                    raise ValueError("turn outside scored window")
        if not group or expected or len(batch) < spec["batch"]:
            raise ValueError("incomplete window")
    if windows:
        raise ValueError("unexpected window")


def score(folder):
    receipt = folder / "complete.sha256"
    journal = folder / "requests.jsonl"
    if not receipt.is_file():
        raise ValueError("missing completion record")
    raw = journal.read_bytes()
    if hashlib.sha256(raw).hexdigest() != receipt.read_text().strip():
        raise ValueError("journal changed after capture")
    rows = [json.loads(line) for line in raw.splitlines()]
    check_windows(rows)
    for row in rows:
        if (not mixed_score.successful(row) or row["input"] != row["length"]
                or row["tokens"] != row["budget"] or row["finish"] != "length"):
            raise ValueError("failed or short request")
        expected = row["target"] if row["kind"] == "turn" else 0
        if row.get("cached") != expected:
            raise ValueError("missing or unexpected cache count")
    results = mixed_score.score(rows)
    if len(results) != 16 or any("H3" not in r for r in results):
        raise ValueError("incomplete paired blocks")
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("capture")
    run.add_argument("--base", required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--run-id", type=int, required=True)
    run.add_argument("folder", type=Path)
    commands.add_parser("score").add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.command == "capture":
        capture(args.folder, args.base, args.model, args.run_id)
    else:
        results = score(args.folder)
        mixed_score.table(results, args.folder / "blocks.csv")
        print(json.dumps(list(mixed_score.describe(results)), indent=2))


if __name__ == "__main__":
    main()
