"""Verify request placement and reconstruct matched startup measurements."""
import argparse
import csv
import hashlib
import io
import json
import re
from pathlib import Path
from statistics import median

from placement1214 import schedule
from startup1214 import read_csv
from startup_report import ROOT, check_rows, require


def pattern(points, cutoff):
    sizes = [1]
    for left, right in zip(points, points[1:]):
        if right[0] - left[0] >= cutoff:
            sizes.append(1)
        else:
            sizes[-1] += 1
    return "-".join(map(str, sizes))


def score(rows):
    first_dispatch = min(float(r["dispatch"]) for r in rows)
    ordered = sorted(((float(r["first"]) - first_dispatch) * 1000, int(r["replica"]))
                     for r in rows)
    last_terminal = max(float(r["end"]) for r in rows)
    span = last_terminal - first_dispatch
    starts = [v for v, _ in ordered]
    return dict(last_ms=starts[-1], first_ms=starts[0], span_ms=starts[-1] - starts[0],
                dispatch_ms=1000 * (max(float(r["dispatch"]) for r in rows) - first_dispatch),
                throughput=sum(int(r["tokens"]) for r in rows) / span,
                order="".join(str(i) for _, i in ordered),
                **{f"group_{limit}": pattern(ordered, limit) for limit in (150, 250, 350)})


def paired(table):
    """Keep each comparison within one block and summarize the six differences."""
    lookup = {(r["block"], r["size"]): r for r in table}
    result = {}
    for size in (5, 7):
        pairs = [(lookup[b, 4], lookup[b, size]) for b in range(1, 7)]
        shifts = [x["last_ms"] - a["last_ms"] for a, x in pairs]
        ratios = [100 * (x["last_ms"] / a["last_ms"] - 1) for a, x in pairs]
        rates = [100 * (x["throughput"] / a["throughput"] - 1) for a, x in pairs]
        result[size] = dict(delta_ms=list(map(round, shifts)),
                            median_delta_ms=round(median(shifts), 1),
                            median_change_pct=round(median(ratios), 2),
                            median_output_change_pct=round(median(rates), 2))
    return result


def analyze(rows, warm, overlap):
    plan = list(schedule())
    expected = [(f"b{block}-{size}{8-size}", 8) for block, size, _ in plan]
    check_rows(warm, [("warm", 8)], 32)
    check_rows(rows, expected, 1024)
    require([r["burst"] for r in overlap] == ["warm"] + [b for b, _ in expected], "overlap coverage")
    require(all(r["overlap"] in ("0", "1") for r in overlap), "overlap flags")
    require(all(r["more_running_before"] in ("0", "1", "tie") for r in overlap),
            "background snapshot")
    salts = set()
    prompts = {}
    table = []
    for block, size, targets in [(0, 4, (0, 1)*4)] + plan:
        name = f"b{block}-{size}{8-size}" if block else "warm"
        group = [r for r in rows if r["burst"] == name] if block else warm
        for r in group:
            i = int(r["position"])
            require(r["assigned"] == r["replica"] == str(targets[i]), "placement mismatch")
            prompt, salt = r["prompt_sha256"], r["salt_sha256"]
            require(all(re.fullmatch(r"[0-9a-f]{64}", s) for s in (prompt, salt)), "digest")
            require(salt not in salts, "repeated salt")
            salts.add(salt)
            require(prompts.setdefault((block, i), prompt) == prompt, "unmatched prompts")
        if block:
            table.append(dict(block=block, size=size, burst=name, **score(group)))
    require(len(set(prompts.values())) == 56, "reused prompt across positions or blocks")
    return table


def summary_csv(table):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=table[0].keys(), lineterminator="\n")
    writer.writeheader()
    for r in table:
        writer.writerow({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})
    return out.getvalue()


def read_table(root):
    return analyze(*[list(read_csv(root / name)) for name in
                     ("requests.csv", "warmup.csv", "overlap.csv")])


def verify(root):
    config = json.loads((root / "workload.json").read_text())
    for field, path in [("baseline_sha256", "configs/1214/baseline.json"),
                        ("client_sha256", "reproduce/cold_burst.py"),
                        ("driver_sha256", "reproduce/placement1214.py")]:
        require(hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == config[field], field)
    require([config[k] for k in ("seed", "blocks", "input_tokens", "output_tokens",
                                 "warmup_output_tokens")] == [20261221, 6, 65536, 1024, 32], "recipe")
    table = read_table(root)
    require((root / "bursts.csv").read_bytes() == summary_csv(table).encode(), "burst summary")
    result = dict(scored=144, paired=paired(table), arms={})
    for size in (4, 5, 7):
        arm = [row for row in table if row["size"] == size]
        target = "-".join(["2"] * (8 - size) + ["1"] * (2*size - 8))
        result["arms"][size] = dict(
            median_last_ms=round(median(r["last_ms"] for r in arm), 1),
            median_output_per_s=round(median(r["throughput"] for r in arm), 1),
            predicted_grouping=target,
            matches={k: sum(r[f"group_{k}"] == target for r in arm) for k in (150, 250, 350)},
            heavy_last=sum(r["order"][-1] == str((r["block"]-1) % 2) for r in arm)
            if size > 4 else None)
    return result


def draw(rows, table, path):
    """Each block is a matched set. Keep both replicas visible even at close starts."""
    import math
    end = max(item["last_ms"] for item in table)
    step = math.ceil(end / 500) * 100
    scale = 530 / (5 * step)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 860 1010" role="img" aria-labelledby="title desc">',
           '<title id="title">Time to first visible text by replica split</title>',
           '<desc id="desc">Each dot marks a stream’s first visible text after the earliest dispatch in its burst. The right column gives the time until all eight streams showed text.</desc>',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="Arial, sans-serif" font-size="19" fill="#183451">',
           '<text x="18" y="33" font-size="24" font-weight="bold">First visible text from the first dispatch in each burst</text>',
           '<text x="18" y="68">Split = requests on replica 0 / replica 1</text>',
           '<text x="483" y="68" fill="#006a91">● Replica 0 (upper)</text>',
           '<text x="666" y="68" fill="#ae450a">● Replica 1 (lower)</text>',
           '<text x="18" y="123">Block</text><text x="94" y="123">Split</text>',
           '<text x="777" y="102" text-anchor="middle">All streams</text>',
           '<text x="777" y="124" text-anchor="middle">showing text (s)</text>']
    for block in range(1, 7):
        y = 136 + (block - 1) * 142
        if block % 2:
            svg.append(f'<rect x="8" y="{y}" width="844" height="140" fill="#f2f6fa"/>')
        svg.append(f'<text x="38" y="{y + 76}" font-weight="bold">{block}</text>')
    for i in range(6):
        x = 160 + i * 106
        svg.append(f'<text x="{x}" y="123" text-anchor="middle">{step*i/1000:g} s</text>')
        svg.append(f'<path d="M{x} 136 V986" stroke="#c9d5e3"/>')
    for item in table:
        y = 160 + 142 * (item["block"] - 1) + 46 * (4, 5, 7).index(item["size"])
        group = [r for r in rows if r["burst"] == item["burst"]]
        start = min(float(r["dispatch"]) for r in group)
        left = sum(r["replica"] == "0" for r in group)
        svg.append(f'<text x="94" y="{y+5}">{left} / {8-left}</text>')
        svg.append(f'<text x="777" text-anchor="middle" y="{y+5}">{item["last_ms"]/1000:.3f} s</text>')
        svg.append(f'<path d="M160 {y} h530" stroke="#dfe6ed"/>')
        for row in group:
            t = (float(row["first"]) - start) * 1000
            color, shift = ("#006a91", -7) if row["replica"] == "0" else ("#ae450a", 7)
            svg.append(f'<circle cx="{160+t*scale:.2f}" cy="{y+shift}" r="5" fill="{color}">'
                       f'<title>{t:.1f} ms</title></circle>')
    path.write_text("\n".join(svg + ["</g></svg>"]) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--svg", type=Path)
    args = parser.parse_args()
    root = ROOT / "results/1214-placement"
    print(json.dumps(verify(root), indent=2))
    if args.svg:
        draw(list(read_csv(root / "requests.csv")), read_table(root), args.svg)
