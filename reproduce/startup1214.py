"""Rebuild first-visible timelines using only the Python standard library."""
import argparse
import csv
import math
from collections import defaultdict
from html import escape
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parents[1] / "results/1214-paired-k5"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as source:
        yield from csv.DictReader(source)


def archive_rows():
    keys = {(r["stage"], r["order"]) for r in read_csv(ARCHIVE / "coverage.csv")
            if r["stage"] in ("C_before", "C_restore")
            and r["panel"] == "fixed" and r["case"] == "64000-c8"}
    if keys != {(s, n) for s in ("C_before", "C_restore") for n in ("4", "8", "12")}:
        raise ValueError("Unexpected historical coverage")
    for row in read_csv(ARCHIVE / "observations.csv"):
        key = row["stage"], row["order"]
        if key in keys:
            if (row["ok"], row["tokens"], row["cached"]) != ("True", "2048", "0"):
                raise ValueError("Unexpected historical workload")
            yield dict(row, burst=" ".join(key), width=8)


def timelines(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["burst"]].append(row)
    for name, group in groups.items():
        width = int(group[0]["width"])
        if (width < 1 or len(group) != width or
                {int(r["position"]) for r in group} != set(range(width)) or
                any(int(r["width"]) != width for r in group)):
            raise ValueError(f"{name}: missing or duplicate positions")
        dispatch = [float(r["dispatch"]) for r in group]
        points = []
        for row, start in zip(group, dispatch):
            first = float(row["first"])
            if not (math.isfinite(first) and 0 <= start <= first):
                raise ValueError(f"{name}: invalid time")
            replica = row.get("replica", "")
            points.append(((first - min(dispatch)) * 1000,
                           "?" if replica in ("", "-1") else replica))
        yield name, (max(dispatch) - min(dispatch)) * 1000, sorted(points)


def render(data, out):
    """Use different heights for replicas and tooltips for exact timings."""
    last = max(points[-1][0] for _, _, points in data)
    step = max(100, math.ceil(last / 600) * 100)
    height = 104 + 56 * len(data)
    scale = 780 / (6 * step)
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 {height}">',
           '<rect width="100%" height="100%" fill="white"/>',
           '<g font-family="sans-serif" font-size="15" fill="#173452">',
           '<text x="16" y="25">First visible text since earliest dispatch (ms)</text>']
    colors = {"0": "#006a91", "1": "#ae450a", "?": "#535d6e"}
    labels = {r for _, _, points in data for _, r in points}
    for i, (label, color) in enumerate(colors.items()):
        if label not in labels:
            continue
        x = 636 + 126 * i
        legend = "Unattributed" if label == "?" else f"Replica {label}"
        svg.append(f'<text x="{x}" y="25" fill="{color}">{legend}</text>')
    for i in range(7):
        x = 200 + 130 * i
        svg.append(f'<path d="M{x} 54 V{height-18}" stroke="#d6e1ed"/>')
        svg.append(f'<text x="{x}" y="48" text-anchor="middle">{i * step}</text>')
    for i, (name, _, points) in enumerate(data):
        y = 82 + 56 * i
        svg.append(f'<text x="16" y="{y+5}">{escape(name)}</text>')
        svg.append(f'<path d="M200 {y} h780" stroke="#d6e1ed"/>')
        for j, (t, replica) in enumerate(points):
            offset = {"0": -9, "1": 9}.get(replica, 6 if j % 2 else -6)
            color = colors.get(replica, colors["?"])
            svg.append(f'<circle cx="{200+t*scale:.2f}" cy="{y+offset}" r="5" fill="{color}">'
                       f'<title>{t:.1f} ms, replica {escape(replica)}</title></circle>')
    out.write_text("\n".join(svg + ["</g></svg>"]) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, help="Use new bursts instead of paired K5")
    parser.add_argument("--svg", type=Path)
    args = parser.parse_args()
    data = list(timelines(read_csv(args.csv) if args.csv else archive_rows()))
    if not data or (not args.csv and len(data) != 6):
        raise ValueError("Missing bursts")
    print("burst | dispatch spread (ms) | first visible (ms) | adjacent gaps (ms)")
    for name, spread, points in data:
        times = [t for t, _ in points]
        gaps = [b - a for a, b in zip(times, times[1:])]
        print(name, round(spread, 2), list(map(round, times)), list(map(round, gaps)), sep=" | ")
    if args.svg:
        render(data, args.svg)


if __name__ == "__main__":
    main()
