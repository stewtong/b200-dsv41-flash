"""Rebuild the two report figures from locally verified 1214 results."""
import argparse
import csv
import io
from html import escape
from pathlib import Path
from statistics import median

import profile_pins1214
import release1214
from replay1214 import require


def rows(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def throughput(study):
    source = rows(study / "fixed.csv")
    for width in (1, 8):
        for stage in ("C_before", "A", "C_restore"):
            group = [r for r in source if r["case"] == f"64000-c{width}"
                     and r["metric"] == "verified_tokens_per_s"
                     and r["stage"] == stage and r["usable"] == "yes"]
            require(sorted(r["repeat"] for r in group) == ["0", "1", "2"], "burst coverage")
            rates = [float(r["value"]) for r in group]
            yield dict(concurrency=width, stage=stage, bursts=len(rates),
                       min_output_tps=min(rates), median_output_tps=median(rates),
                       max_output_tps=max(rates))


PANELS = (("first_ms", "First text (ms)", 13000),
          ("decode_tps", "Decode (tokens/s)", 1100),
          ("output_tps", "Output (tokens/s)", 900))


def latency(study):
    source = rows(study / "ranges.csv")
    for metric, _, _ in PANELS:
        selected = [r for r in source if r["metric"] == metric
                    and r["arm"] in ("A0", "A1") and r["workload"].endswith("-c1")]
        workloads = {r["workload"] for r in selected}
        require(len(workloads) == 9 and len(selected) == 18, "single-stream coverage")

        def order(name):
            size, output, cache, _ = name.split("-")
            return cache, int(size), int(output)

        for name in sorted(workloads, key=order):
            cache, size, output = order(name)
            for arm in ("A0", "A1"):
                row, = [r for r in selected if r["workload"] == name and r["arm"] == arm]
                require(row["count"] == "10", "control coverage")
                yield dict(input_tokens=size, output_tokens=output, cache=cache, metric=metric,
                           arm=arm, bursts=10, minimum=row["min"], median=row["median"],
                           maximum=row["max"])


def table(records):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return out.getvalue()


def label(x, y, text, size=19, bold=False, anchor="start", color="#152d45"):
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
            f'fill="{color}" font-weight="{700 if bold else 400}">{escape(str(text))}</text>')


def svg(height, title, detail, marks):
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 {height}" '
        'role="img" aria-labelledby="title detail">',
        f'<title id="title">{escape(title)}</title>',
        f'<desc id="detail">{escape(detail)}</desc>',
        '<rect width="100%" height="100%" fill="#f7f9fc"/>',
        '<g font-family="Arial, sans-serif">',
        label(22, 37, title, 23, True), label(22, 69, detail),
        *marks, '</g>', '</svg>', ''
    ])


def burst_chart(data):
    change = 100 * (data[3]["median_output_tps"] / data[4]["median_output_tps"] - 1)
    stages = {"C_before": "1214 initial", "A": "1017 baseline", "C_restore": "1214 repeat"}
    marks = [label(22, 97, "Aggregate output tokens/s from first dispatch to final completion."),
             label(22, 125, "Three bursts per row in run order. Bars show medians. Whiskers show ranges.")]
    for i, r in enumerate(data):
        y = 207 + i * 43 + (i // 3) * 105
        if i % 3 == 0:
            heading = ("1 request · Inconclusive" if i == 0 else
                       f"8 concurrent requests · 1214 initial vs 1017  {change:+.1f}%")
            marks.append(label(22, y - 40, heading, 21, True))
            marks.append(label(778, y - 40, "Median (min to max)", 17, True, "end"))
            for tick in range(0, 2001, 500):
                x = 172 + tick * 0.18
                marks += [f'<path d="M{x} {y-20}v126" stroke="#c6d0dd"/>',
                          label(x, y + 129, f"{tick:,}", 17, False, "middle")]
        lo, mid, hi = [r[k + "_output_tps"] for k in ("min", "median", "max")]
        color = "#365997" if r["stage"] == "A" else "#006f68"
        marks += [label(22, y + 6, stages[r["stage"]], 19, True),
                  f'<rect x="172" y="{y-9}" width="{mid*0.18:.2f}" height="18" fill="{color}"/>',
                  f'<path d="M{172+lo*0.18:.2f} {y-12}v24m0 -12h{(hi-lo)*0.18:.2f}m0 -12v24" '
                  'stroke="#10253b" stroke-width="2"/>',
                  label(778, y + 6, f"{mid:,.1f} ({lo:,.1f} to {hi:,.1f})", 18, False, "end")]
    return svg(591, "Cold-request throughput on two TP4 replicas",
               "Fast with thinking off. Each request used 64,000 input and 2,048 output tokens.",
               marks)


def control_chart(data):
    marks = [label(22, 99, "Top bar  A0 · Original", 19, True, color="#006f68"),
             label(292, 99, "Bottom bar  A1 · Restored", 19, True, color="#365997"),
             label(22, 130, "First-text scales differ. Output rate uses total time. K = 1,000 tokens.")]
    for cache, top in (("cold", 173), ("warm", 634)):
        marks.append(label(22, top, cache.capitalize() + " prompts", 21, True))
        marks.append(label(22, top + 29, "Input / output", 18))
        for i, (metric, title, ceiling) in enumerate(PANELS):
            x = 178 + 206 * i
            if metric == "first_ms" and cache == "warm":
                ceiling = 150
            marks += [label(x, top, title, 18, True),
                      label(x, top + 29, f"0 to {ceiling:,}", 18)]
            group = [r for r in data if r["metric"] == metric and r["cache"] == cache]
            for j, row in enumerate(group):
                y = top + 65 + (j // 2) * 61
                v = float(row["median"])
                require(0 <= v <= ceiling, "metric outside chart scale")
                if j % 2 == 0:
                    if i == 0:
                        name = f'{row["input_tokens"]//1000}K / {row["output_tokens"]:,}'
                        marks.append(label(22, y + 14, name))
                    pair = f'{v:,.1f} / {float(group[j+1]["median"]):,.1f}'
                    marks.append(label(x, y, pair))
                offset, color = (8, "#006f68") if j % 2 == 0 else (19, "#365997")
                marks += [f'<rect x="{x}" y="{y+offset}" width="184" height="8" fill="#dfe6ef"/>',
                          f'<rect x="{x}" y="{y+offset}" width="{184*v/ceiling:.2f}" '
                          f'height="8" fill="{color}"/>']
    marks.append('<path d="M22 591h756" stroke="#aabacc"/>')
    return svg(866, "Single-request latency and throughput with CPU Engram offload",
               "One 1214 engine. Each pair shows the original and restored medians over ten bursts.",
               marks)


def build(root, output):
    require(not output.exists() and not output.is_symlink(), "use a fresh output directory")
    parent = output.parent.resolve(strict=True)
    require(not any(p.samefile(root) for p in (parent, *parent.parents)), "output inside results")
    for study in (release1214.PAIRED, release1214.FOCUSED, *profile_pins1214.PINS):
        folder = root / study
        require(not folder.is_symlink(), "linked study")
        if study in profile_pins1214.PINS:
            profile_pins1214.verify(folder)
        else:
            release1214.verify(folder)
    files = {}
    for name, records, chart in (
        ("throughput", list(throughput(root / release1214.PAIRED)), burst_chart),
        ("latency", list(latency(root / release1214.FOCUSED)), control_chart),
    ):
        files[name + ".csv"] = table(records)
        files[name + ".svg"] = chart(records)
    output.mkdir()
    for name, text in files.items():
        (output / name).write_bytes(text.encode("utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.results, args.output)
