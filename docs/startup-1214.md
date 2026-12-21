# Eight requests started in five groups on B200

In all six cold bursts of eight requests on DeepSeek V4.1 Flash 1214, the first visible text arrived in groups of **2, 2, 2, 1 and 1**. Dispatch took less than 18 ms. The last stream showed text 2.07 to 2.09 seconds after the first.

![Six timelines with three pairs followed by two single starts](startup-historical.svg)

The [paired K5 study](paired-k5-1214.md) ran vLLM 0.35.0 on two tensor-parallel replicas with four B200s each. These requests used nominal 64,000-token inputs, 2,048 output tokens and thinking off. A 5/3 split between replicas could explain the final two starts if each replica advanced one long prompt at a time. The archived replica field is unknown for every request.

## Reproduce the timing from the published rows

Run from the repository root with Python 3.13. The commands need no GPU or model access.

```sh
python3 -B reproduce/verify_result_package.py results/1214-paired-k5
python3 -B reproduce/startup1214.py --svg startup.svg
```

The scorer selects the fixed `64000-c8` rows in `C_before` and `C_restore` from [coverage](../results/1214-paired-k5/coverage.csv) and joins [observations](../results/1214-paired-k5/observations.csv) by stage and order. Each dot shows a stream's first nonempty content relative to the earliest dispatch in its burst. Vertical offsets separate nearby dots. The chart uses the client clock. Server generation can precede visible text.

Sort the eight starts in each burst and subtract consecutive timestamps before rounding. Gaps after starts 1, 3 and 5 ranged from 11 to 57 ms. The other gaps ranged from 476 to 542 ms. This describes the observed data. The scorer reports every gap for new workloads.
