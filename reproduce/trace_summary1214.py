"""Recount sanitized trace summaries. No host access or GPU dependencies."""

from statistics import median
from replay1214 import require

CASES = ((8000, 256, "cold"), (64000, 2048, "cold"), (64000, 512, "warm"), (192000, 512, "warm"))
KEYS = set("""input output cache repeat cached first_ns last_ns end_ns""".split())
TRACED = set(
    """classification steps union_ns prefill_before_first_ns schedule_ns dispatch_skew_ns
    equal_rank_counts equal_launch_counts joined_steps uncertain_coverage hard_loss
    kernels unassigned outside async_tail""".split()
)
FAMILIES = set(
    """fused_mhc_collective collective candidate_mask candidate_scores candidate_store
    sparse_remap index_topk selection attention_indices index_expansion index_metadata sparse_index
    dense_index index attention engram expert_routing mhc_norm norm_quant cache expert_bmm
    dense_splitk matmul sampling other memcpy memset""".split()
)
LABELS = {p + "/" + f for p in ("prefill", "decode", "verify", "unassigned") for f in FAMILIES}
LABELS.update(("mixed_overlap", "unattributed"))


def integer(n):
    return type(n) is int and n >= 0


def validate(row):
    traced = row["repeat"] >= 0
    require(set(row) == (KEYS | TRACED if traced else KEYS), "unexpected observation fields")
    require(
        all(integer(row[k]) for k in KEYS - {"cache", "repeat"})
        and type(row["repeat"]) is int
        and 0 < row["first_ns"] <= row["last_ns"] <= row["end_ns"],
        "trace clock",
    )
    warm = row["cache"] == "warm"
    require(row["cached"] == (row["input"] - 128 if warm else 0), "cache count")
    if not traced:
        return
    require(
        row["classification"] == ("unclassified" if warm else "correlated"),
        "original classification",
    )
    require(
        all(
            type(row[k]) is bool
            for k in (
                "equal_rank_counts",
                "equal_launch_counts",
                "joined_steps",
                "uncertain_coverage",
                "hard_loss",
                "async_tail",
            )
        ),
        "trace flags",
    )
    require(
        all(
            integer(row[k])
            for k in (
                "kernels",
                "unassigned",
                "outside",
                "schedule_ns",
                "dispatch_skew_ns",
                "prefill_before_first_ns",
            )
        )
        and row["kernels"] > 0
        and row["dispatch_skew_ns"] < 5000000
        and row["schedule_ns"] < row["first_ns"]
        and 0 < row["prefill_before_first_ns"] <= row["first_ns"],
        "range bounds",
    )
    times = row["union_ns"]
    require(
        set(times) <= LABELS
        and all(integer(x) for x in times.values())
        and sum(times.values()) == row["end_ns"],
        "wall time partition",
    )
    groups = row["steps"]
    require(len(groups) == len({(g["phase"], g["tokens"]) for g in groups}), "duplicate grid")
    for g in groups:
        counts = {"steps", "tokens", "padded", "graph", "nodes", "complete", "accepted", "drafts"}
        require(
            set(g) == counts | {"phase", "mode"}
            and all(integer(g[k]) for k in counts)
            and 0 < g["tokens"] <= g["padded"] <= 8192
            and g["steps"] > 0
            and g["phase"] in ("prefill", "verify")
            and g["mode"] in ("PIECEWISE", "FULL")
            and max(g["graph"], g["nodes"], g["complete"]) <= g["steps"]
            and g["accepted"] <= g["drafts"] <= 5 * g["steps"],
            "step coverage",
        )
        if g["phase"] == "verify":
            require(
                g["mode"] == "FULL"
                and g["tokens"] == g["padded"] == 6
                and g["drafts"] == 5 * g["steps"],
                "verification shape",
            )
        else:
            require(g["mode"] == "PIECEWISE" and g["drafts"] == 0, "prefill shape")
    pre = [g for g in groups if g["phase"] == "prefill"]
    require(
        len(groups) > len(pre)
        and sum(g["steps"] * g["tokens"] for g in pre)
        == row["input"] - row["cached"] + (128 if warm else 0),
        "prefill accounting",
    )
    grid = sorted((g["tokens"], g["padded"], g["steps"]) for g in pre)
    expected = (
        [(256, 256, 1)]
        if warm
        else ([(8000, 8192, 1)] if row["input"] == 8000 else [(6656, 6656, 1), (8192, 8192, 7)])
    )
    require(grid == expected, "unexpected prefill grid")
    # Prefill emits one token. Each verification step can add one sampled
    # token and its accepted drafts. The output cap can trim the last step.
    capacity = 1 + sum(
        g["steps"] + g["accepted"] for g in groups if g["phase"] == "verify"
    )
    require(capacity >= row["output"], "insufficient decode tokens")


def summarize(rows):
    require(len(rows) == 20, "trace schedule")
    result = {}
    for i, (n, budget, cache) in enumerate(CASES):
        case = rows[i * 5 : i * 5 + 5]
        for repeat, row in enumerate(case, -1):
            validate(row)
            require(
                (row["input"], row["output"], row["cache"], row["repeat"])
                == (n, budget, cache, repeat),
                "case order",
            )
        off, *samples = case
        steps = [g for r in samples for g in r["steps"]]

        def count(phase, key):
            return sum(g[key] for g in steps if g["phase"] == phase)

        def stats(sequence):
            data = list(sequence)
            return dict(median=median(data), minimum=min(data), maximum=max(data))

        exclusive = {
            key: stats(r["union_ns"].get(key, 0) / 1e6 for r in samples)
            for key in sorted(set().union(*(set(r["union_ns"]) for r in samples)))
        }
        full = all(
            r["joined_steps"]
            and not r["hard_loss"]
            and r["equal_rank_counts"]
            and r["equal_launch_counts"]
            for r in samples
        )
        result[f"{n}-{budget}-{cache}"] = dict(
            capture_off_ms={k: off[k + "_ns"] / 1e6 for k in ("first", "end")},
            traced_ms={k: stats(r[k + "_ns"] / 1e6 for r in samples) for k in ("first", "end")},
            relative_to_off_pct={
                k: stats(100 * (r[k + "_ns"] / off[k + "_ns"] - 1) for r in samples)
                for k in ("first", "end")
            },
            first_schedule_ms=stats(r["schedule_ns"] / 1e6 for r in samples),
            prefill_busy_before_first_ms=stats(r["prefill_before_first_ns"] / 1e6 for r in samples),
            partition_ms=exclusive,
            partition_ms_per_output={k: v["median"] / budget for k, v in exclusive.items()},
            warm_replay_explanation_only=cache == "warm",
            coverage_checks_pass=full,
            warning_reports=sum(r["uncertain_coverage"] for r in samples),
            prefill_steps=count("prefill", "steps"),
            verify_steps=count("verify", "steps"),
            four_rank_prefill_graphs=count("prefill", "graph"),
            four_rank_verify_graphs=count("verify", "graph"),
            four_rank_prefill_nodes=count("prefill", "nodes"),
            four_rank_verify_nodes=count("verify", "nodes"),
            accepted=count("verify", "accepted"),
            drafted=count("verify", "drafts"),
        )
    return result
