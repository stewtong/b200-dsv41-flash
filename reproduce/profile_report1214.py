"""Render the eight decision metrics and the four diagnostic cases from verified packages."""

import argparse
import csv
import io
from pathlib import Path
from xml.sax.saxutils import escape

from profile_pins1214 import verify
from profile_controls1214 import PRIMARY, BURSTS
from replay1214 import read

LABELS = [
    "Cold 64K / 2,048   |   First text (ms)",
    "Cold 64K / 2,048   |   Decode tokens/s",
    "Cold 64K / 2,048   |   Output tokens/s",
    "Warm 192K / 512   |   First text (ms)",
    "Cold 64K / 2,048   |   4 streams",
    "Warm 64K / 512   |   4 streams",
    "Cold 64K / 2,048   |   8 streams",
    "Warm 64K / 512   |   8 streams",
]
ARMS = ("A0", "A1")
COLORS = ("#435678", "#94521b")
NAMES = ("Before", "Restored")


def chart(result, replay=False):
    arms = ("A0", "W1", "A1") if replay else ARMS
    names = ("Before", "Replay off", "Restored") if replay else NAMES
    colors = (COLORS[0], "#00796b", COLORS[1]) if replay else COLORS
    title = ("Disabling bounded replay on four B200 GPUs" if replay
             else "Controls before and after profiling on four B200 GPUs")

    def column(i):
        return 754 + 136 * i if replay else 812 + 165 * i

    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 1070" role="img">',
        f"<title>{title}</title>",
        "<desc>Each point shows a median and each line spans ten bursts. Each row has its own scale.</desc>",
        '<rect width="1120" height="1070" fill="#ffffff"/>',
        '<g font-family="Arial, sans-serif" fill="#152438">',
    ]

    def text(x, y, label, size=16, bold=False, color="#152438", anchor="start"):
        weight = 700 if bold else 400
        lines.append(
            f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" '
            f'font-weight="{weight}" fill="{color}">{escape(label)}</text>'
        )

    text(32, 43, title, 29, True)
    text(
        32,
        74,
        "DeepSeek V4.1 Flash 1214   /   vLLM 0.35.0   /   One engine   /   " + result["outcome"],
        18,
    )
    text(
        32,
        104,
        "Dots show medians. Lines span ten bursts. Each row has its own scale. K = 1,000 tokens.",
    )
    for i, label in enumerate(names):
        text(column(i), 141, label, 17, True, colors[i], "middle")
    for row, ((cell, field), title) in enumerate(zip(PRIMARY + BURSTS, LABELS, strict=True)):
        y = 190 + row * 101 + (38 if row >= 4 else 0)
        if row == 0:
            text(32, y - 49, "Single stream", 18, True)
        if row == 4:
            text(32, y - 48, "Concurrent output tokens/s across the burst", 18, True)
        if row % 2 == 0:
            lines.append(f'<rect x="24" y="{y - 37}" width="1072" height="94" fill="#f3f6fa"/>')
        series = [result["measurements"][a][cell + "/" + field] for a in arms]
        stats = []
        for s in series:
            points = s["bursts" if replay else "values"]
            stats.append(dict(median=s["median"], minimum=min(points), maximum=max(points)))
        lo = min(s["minimum"] for s in stats)
        hi = max(s["maximum"] for s in stats)

        def x(value):
            return round(365 + (value - lo) * 296 / (hi - lo), 2) if hi > lo else 513

        text(32, y, title, 17, True)
        text(32, y + 24, "Lower is faster" if field == "first_ms" else "Higher is faster", 15)
        for j, (item, color) in enumerate(zip(stats, colors, strict=True)):
            yj = y + (j - (len(arms) - 1) / 2) * (16 if replay else 24)
            lines.append(
                f'<path d="M{x(item["minimum"])} {yj} H{x(item["maximum"])}" '
                f'stroke="{color}" stroke-width="3"/>'
            )
            lines.append(f'<circle cx="{x(item["median"])}" cy="{yj}" r="5" fill="{color}"/>')
            text(column(j), y + 6, f"{item['median']:,.2f}", 18, True, color, "middle")
        text(365, y + 44, f"{lo:,.2f}", 14)
        text(661, y + 44, f"{hi:,.2f}", 14, anchor="end")
    text(
        32,
        1031,
        "Warm 192K first text drifted by 8.34% between controls. The limit was 5%. Both controls used bounded replay."
        if replay else "Both controls use CPU Engram offload and bounded replay. Neither includes profiler timings.",
    )
    lines.extend(["</g>", "</svg>"])
    return "\n".join(lines) + "\n"


def table(headers, data):
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(headers)
    writer.writerows(data)
    return buf.getvalue()


def build(results):
    controls = results / "1214-profile-controls"
    pair = verify(controls)
    replay = verify(results / "1214-prefix-replay")
    values = []
    for window, result in (("profile-controls", pair), ("prefix-replay", replay)):
        for arm, measures in result["measurements"].items():
            for key, summary in measures.items():
                series = summary.get("bursts", summary.get("values"))
                values.append(
                    [
                        window,
                        arm,
                        *key.split("/"),
                        len(series),
                        min(series),
                        summary["median"],
                        max(series),
                    ]
                )
    traces = read(controls / "diagnostics.json")["summary"]
    diagnostics = []
    for case, item in traces.items():
        for field in ("first", "end"):
            stats = item["traced_ms"][field]
            diagnostics.append(
                [
                    case,
                    field,
                    item["capture_off_ms"][field],
                    stats["minimum"],
                    stats["median"],
                    stats["maximum"],
                    item["relative_to_off_pct"][field]["median"],
                    item["warning_reports"],
                    item["prefill_busy_before_first_ms"]["median"],
                ]
            )
    return {
        "controls.svg": chart(pair),
        "prefix-replay.svg": chart(replay, replay=True),
        "decision-metrics.csv": table(
            ["window", "arm", "cell", "metric", "n", "min", "median", "max"], values
        ),
        "capture-timings.csv": table(
            [
                "case",
                "metric",
                "off_ms",
                "traced_min_ms",
                "traced_median_ms",
                "traced_max_ms",
                "median_difference_percent",
                "warnings",
                "prefill_busy_before_first_median_ms",
            ],
            diagnostics,
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    files = build(args.results)
    args.dest.mkdir()
    for key, data in files.items():
        (args.dest / key).write_bytes(data.encode())


if __name__ == "__main__":
    main()
