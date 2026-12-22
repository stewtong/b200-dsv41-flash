<!-- register: technical report | reader: inference engineer | consumed: select a B200 workload and reproduce recorded results -->
<a name="deepseek-v41-flash-1214-on-eight-b200s"></a>
# DeepSeek V4.1 Flash 1214 benchmarks on eight NVIDIA B200 GPUs

This repository contains [deployment configurations](../../configs/), [benchmark scripts](../../reproduce/README.md) and [results](../../results/) for DeepSeek V4.1 Flash releases 1017 and 1214. The goal was to serve coding agents with a million-token context window using vLLM on a single node with eight NVIDIA B200 GPUs.

The 1214 deployment ran vLLM 0.35.0 with two four-GPU replicas. It kept the layout from the [1017 benchmarks](../1017/README.md), with four-way tensor parallelism (TP4) on each replica. The [1214 configuration](../../configs/1214/baseline.json) allows 1,048,576 tokens per request, including both input and output.

- [Interactive and batch traffic](#concurrency-and-batching-benchmarks). For one user with a fresh 65,536-token prompt, median time to first visible text rose with 36 batch jobs outstanding. Background traffic varied across windows.
- [1017 and 1214 throughput](#the-1214-deployment-delivered-more-output-at-eight-concurrent-requests). With eight concurrent requests of 64,000 input and 2,048 output tokens each, median aggregate output rate was 28.1% higher on 1214 than on 1017 in cold bursts. Both the model and vLLM changed.
- [Long prompts and prefix caching](#first-text-arrived-sooner-in-the-warm-512k-trials). The single-request latency chart for one four-GPU replica covers cold inputs up to 1,024,000 tokens and warm inputs up to 512,000. These measurements do not establish capacity for concurrent million-token requests.

[Preview one replica](../launching-1214.md#inspect-the-baseline-launch-without-starting-anything) · [Verify the report offline](#verify-the-report-offline) · [Compare 1017 layouts](../1017/README.md) · [Repository guide](../../README.md)

## Deployment settings for 1214

The [1017 capacity study](../../results/capacity-at-latency-target/report.md) informed the choice of TP4 and fixed DSpark speculative decoding with five draft tokens (K5). On 1017, K5 met the latency target at loads where decoding without speculation missed it. The 1214 tests did not rank layouts or scheduler settings. The gain from K5 over decoding without speculation remains unmeasured on 1214.

Each replica used K5, an FP8 key/value (KV) cache, CPU Engram offload, prefix caching and bounded replay. Chunked prefill had an 8,192-token batch budget. The single-engine tests used four GPUs on the same eight-GPU node. Performance on a standalone four-GPU host remains unknown.

## Findings for 1214

### Concurrency and batching benchmarks

For one user with a fresh 65,536-token prompt, median time to first visible text was **0.95 seconds** without the batch workload and **3.17 seconds** with 36 batch jobs outstanding. Both workloads ran on the two replicas. Background traffic overlapped [all 40 windows](../../results/1214-mixed-load/windows.csv), including the controls.

Each 90-second interactive window had four arrivals of one or four simultaneous requests. The four prompt conditions covered fresh and primed prompts at 8,192 and 65,536 tokens. Within each of eight randomized blocks, we averaged the percentage changes in wait across all four conditions with equal weights. The median of these block averages was **+581% for one user and +409% for four** relative to the windows without the batch workload.

We paired each mixed window with a batch window that had no interactive test requests. The median drop in completed batch output tokens per second was **2.08% with one interactive user and 2.18% with four**. [Mixed-load analysis](../mixed-load-1214.md) · [Block data](../../results/1214-mixed-load/blocks.csv) · [Repeat the test](../mixed-load.md)

| How requests reached the replicas | What happened | Evidence |
|---|---|---|
| Through the router | In each of the six original bursts, eight streams first showed text in groups of 2, 2, 2, 1 and 1. The counters show a 5/3 split without identifying each request’s destination. | [Startup timelines](../startup-1214.md#all-six-original-bursts-split-five-to-three) · [Counts](../../results/1214-startup/historical-counts.csv) |
| Assigned directly | Moving from 4/4 to 5/3 increased throughput by 7.2% and delayed the last stream’s first visible text by 535 ms. These are median paired changes in six matched blocks with overlapping traffic. | [Placement study](../placement-1214.md) · [Burst data](../../results/1214-placement/bursts.csv) |

### Adaptive K5 missed the 5% throughput target at 16 concurrent requests

On a single four-GPU engine, the adaptive run’s median paired throughput was **0.80% higher** than the opening fixed K5 run and **0.03% lower** than the restored run. The two fixed runs differed by 0.90%. It won five of five pairs against the first control and two of five against the second. The model accepted over 99.6% of verified draft tokens on this [synthetic counting task](../adaptive-verification-1214.md).

### The 1214 deployment delivered more output at eight concurrent requests

**[Paired 1017 and 1214 comparison](../paired-k5-1214.md).** For cold Fast bursts on two TP4 engines, 1214 delivered **28.1% more output tokens/s** at eight concurrent requests. At one request the direction varied across repeats. Each request used 64,000 input tokens and generated exactly 2,048. Both the model and vLLM changed. We cannot isolate a weights effect.

At eight requests, median time to first visible text fell from 2.000 to 1.483 seconds and median completion time fell from 11.146 to 8.012 seconds. For each latency, we timed each request from its own dispatch, took the median across eight requests, then took the median across three bursts. Throughput uses the whole burst, from the first dispatch to the last completion. The warm comparison below used a different workload.

![At eight concurrent requests, all six 1214 bursts recorded higher aggregate output throughput than all three 1017 bursts. At one request the ranges overlapped.](figures/throughput.svg)

[Full-size throughput chart](figures/throughput.svg) · The rows show the initial 1214 run (`C_before`), the 1017 baseline (`A`) and the 1214 repeat (`C_restore`). In all six eight-request bursts on 1214, the [replica counters](../../results/1214-startup/historical-counts.csv) recorded five completions on replica 0 and three on replica 1.

| Run order | One request, tokens/s | Eight requests, total tokens/s |
|---|---:|---:|
| 1214, `C_before` | 420.7 (401.9 to 622.2) | 1,823.2 (1,821.0 to 1,851.7) |
| 1017, `A` | 417.6 (385.0 to 465.0) | 1,423.3 (1,189.5 to 1,455.6) |
| 1214, `C_restore` | 448.1 (410.3 to 474.7) | 1,826.1 (1,821.0 to 1,884.2) |

Bars show medians and whiskers span three bursts. Divide all output tokens by elapsed time from first dispatch to last completion. Compute the change as `100 × (median(C_before) / median(A) − 1)` before rounding. The restored 1214 median moved +0.16% at eight requests and +6.52% at one relative to the opening run. The single-request comparison is inconclusive. These bursts measure a fixed amount of work, with no scoring of answer quality or sustained arrivals.

[Chart data](figures/throughput.csv) · [Burst rates](../../results/1214-paired-k5/fixed.csv) · [Per-repeat checks](../../results/1214-paired-k5/guardrails.csv) · [Request rows](../../results/1214-paired-k5/observations.csv)

Across [120 groups](../../results/1214-paired-k5/coverage.csv), 27,933 of 27,934 requests finished. The cold comparisons exclude matching 8K orders 1, 2, 13 and 14 because of prefix reuse. The 64K comparison keeps all three bursts per setting. The [mixed windows](../../results/1214-paired-k5/mixed.csv) count correct tasks before a deadline and include a separate measure of client waiting.

<a name="warm-first-text-and-synthetic-repetition-both-increased"></a>
#### Warm request latency and synthetic repetition

**Paired 1017 and 1214 comparison.** The warm cases used engine 0, one cold request and five warm two-token answers each. Comparing [each Chat and Responses case](../paired-k5-1214.md#four-warm-case-medians-were-22-to-41-ms-slower-on-1214) with its 1017 counterpart, median first text took 22 to 41 ms longer on 1214. The Think replay sent requests directly to both engines.

| Separate workloads | 1017 | 1214 |
|---|---:|---:|
| [Warm first text](../../results/1214-paired-k5/medians.csv), range of four case medians | 378 to 445 ms | 400 to 479 ms |
| [Think windows](../../results/1214-paired-k5/capacity.csv) passing on both replicas of each deployment | 10/14 | 13/14 |
| [Repetition flags](../../results/1214-paired-k5/counts.json) per 12,872 scheduled Think turns | 622 (4.83%) | 1,003 (7.79%) |
| Visible / reasoning only | 447 / 175 | 640 / 363 |
| Length stops / also flagged | 711 / 188 | 1,119 / 310 |

The 14 windows covered ten load settings. Each engine had to meet p95 limits of 10 seconds to first output including reasoning and 30 seconds to completion, finish all turns and drain within 120 seconds without an overload stop. One 1214 stream failed despite HTTP 200. We counted the window as a failure and kept the turn in the denominator. The paired run (order 42) also recorded a usage mismatch. These windows cannot locate a capacity ceiling. The [flag rule](../paired-k5-1214.md#separate-think-replay-windows-measured-latency-and-repetition) can catch repeated code. We treat the increase as a reason to check task quality separately. These results cannot tell us whether a coding agent solved the task or repeated unnecessary work. The separate fixed-length bursts measured tokens delivered without grading the answers.

### First text arrived sooner in the warm 512K trials

For a single 512K input and 512 output tokens, the opening median time to first visible text was 4.94 seconds cold and 123 ms warm. The cold and warm trials used different prompts. The 123 ms excludes the request that primed the prefix cache. These synthetic token-ID completions use different prompts and timing from the interactive Chat cases above.

Each pair below shows the median of ten single-request bursts on one 1214 engine. The first value is the original CPU-offload baseline (A0). The second is the restored baseline (A1) after a test with Engram on the GPU. Both runs used 1214. K means 1,000.

![Median time to first text, decode rate and end-to-end throughput for the original and restored controls. The first-text scales span 0 to 13,000 ms cold and 0 to 150 ms warm. Warm medians stayed below 125 ms through 512K input.](figures/latency.svg)

[Full-size single-request chart](figures/latency.svg) · [Minimum, median and maximum by setting](figures/latency.csv)

| Cache and input / output tokens | First text, ms | Decode, tokens/s | End to end, tokens/s |
|---|---:|---:|---:|
| Cold 8K / 256 | 74.8 / 73.2 | 613.2 / 637.2 | 521.6 / 540.5 |
| Cold 8K / 2,048 | 76.9 / 74.6 | 557.0 / 581.8 | 546.1 / 570.0 |
| Cold 64K / 2,048 | 534.3 / 528.6 | 573.5 / 584.0 | 499.0 / 507.8 |
| Cold 256K / 2,048 | 2,248.2 / 2,240.0 | 683.4 / 661.7 | 390.6 / 383.7 |
| Cold 512K / 512 | 4,942.7 / 4,934.3 | 933.9 / 937.9 | 93.3 / 93.5 |
| Cold 1,024K / 128 | 12,125.9 / 12,114.6 | 526.3 / 509.5 | 10.3 / 10.4 |
| Warm 64K / 512 | 37.2 / 33.1 | 586.3 / 563.7 | 563.4 / 544.7 |
| Warm 192K / 512 | 64.3 / 58.2 | 595.4 / 580.4 | 554.2 / 545.7 |
| Warm 512K / 512 | 122.8 / 116.9 | 957.2 / 798.5 | 778.4 / 673.0 |

Time to first text runs from dispatch to the first visible content. Decode divides output tokens minus one by time between first and last text. End-to-end rate divides all output by time from dispatch to the terminal event. At 512K warm, decode fell 16.6% between controls. Compare individual workloads and keep the two controls separate.

[Chart data and ranges](figures/latency.csv) · [All arms](../../results/1214-single-stream/ranges.csv) · [Opening trials](../../results/1214-single-stream/core/A0/trials.csv) · [Restored trials](../../results/1214-single-stream/core/A1/trials.csv)

#### GPU-resident Engram left less room for KV cache

The 1214 deployment kept CPU offload. Moving Engram to GPU memory reduced reported KV capacity by 73.7%. With Engram on the GPU (E1), cold 64K decode improved 10.21% over the opening baseline and 8.22% over the restored baseline. The target required 10% against both. Warm 192K first text drifted 9.46% between controls, beyond the 5% limit. The speed comparison was inconclusive.

![First-text latency, decode rate, throughput and KV capacity for three Engram settings. GPU-resident Engram reduced reported KV capacity by 73.7% from the initial CPU control.](../../results/1214-single-stream/engram.svg)

[Full-size Engram comparison](../../results/1214-single-stream/engram.svg)

| One engine, ten bursts per timing | CPU A0 | GPU E1 | CPU A1 |
|---|---:|---:|---:|
| [Reported KV tokens](../../results/1214-single-stream/profiles.json) | 38,341,849 | 10,090,487 | 38,341,849 |
| Cold 64K / 2,048 decode, tokens/s | 573.46 | 632.00 | 583.99 |
| Warm 192K / 512 first text, ms | 64.28 | 57.14 | 58.20 |

The [Engram study](../single-stream-tuning.md) counts 999 observations, including 990 timed requests. The protocol calls for 450 separate primes. All 30 supplemental 1,024,000-input retrievals returned three planted codes on the first line with 128 output tokens. The separate qualification reserved 128 output tokens at 1,048,448 input. Neither check establishes concurrent million-token capacity or general long-context accuracy.

### Profiling found extra warm prefill work

[Nsight Systems](../../results/1214-profile-controls/diagnostics.json) recorded four traces per case with one unprofiled diagnostic request per case. All 32 cold 64K prefill steps matched configured graph sizes. The eight warm traces each had 128 uncached tokens and 256 scheduled tokens. The scheduler can revisit one 128-token sliding window. All 16 traces warned of possible event loss. No Nsight Compute measurement establishes saturation or isolates savings in sparse attention.

![Medians and ranges across ten bursts per control. All eight medians stayed within the 5% drift limit before and after profiling.](../replay-1214/controls.svg)

[Full-size profiling controls](../replay-1214/controls.svg)

| Unprofiled medians, ten bursts each | Before | Restored |
|---|---:|---:|
| Cold 64K / 2,048 first text, ms | 534.06 | 532.77 |
| Cold 64K / 2,048 decode, tokens/s | 558.02 | 576.28 |
| Warm 192K / 512 first text, ms | 63.25 | 61.50 |

Absolute drift across the [eight scored control metrics](../../results/1214-profile-controls/controls.json) peaked at 3.27%. The timing decision excludes all traces. [Full table and trace limits](../profile-1214.md#the-original-engine-before-and-after-profiling) · [Diagnostic ranges](../replay-1214/capture-timings.csv)

#### The separate replay experiment missed all targets

The 1214 deployment kept bounded replay enabled. In a separate experiment without profiling (W9), we measured the same 1214 engine with replay enabled (A0), disabled (W1) and restored (A1). Disabling replay needed to cut warm 192K time to first text by 10% against both baselines. Five of eight metrics crossed a loss limit against at least one control. Warm first text drifted 8.34% between controls against a 5% limit, making the comparison **inconclusive**.

![Medians and ranges across ten bursts per setting with bounded replay on, off and restored. Cold 64K first text took longer with replay off. Warm 192K control drift reached 8.34%, above the 5% limit, so the comparison was inconclusive.](../replay-1214/prefix-replay.svg)

[Full-size bounded replay comparison](../replay-1214/prefix-replay.svg)

| Ten bursts each, one engine | On A0 | Off W1 | Restored A1 |
|---|---:|---:|---:|
| Cold 64K / 2,048 first text, ms | 534.70 | 953.54 | 532.26 |
| Warm 192K / 512 first text, ms | 65.95 | 69.77 | 60.45 |
| Supplemental cold 1,024K / 128 first text, s | 12.168 | 23.351 | 12.117 |

The 30 supplemental retrievals stayed outside the score. Their timings describe this run only. The switch changed how the engine maintains the window, so it cannot price the extra 128 tokens in isolation. [Scored comparisons](../../results/1214-prefix-replay/comparison.json) · [Medians and ranges](../replay-1214/decision-metrics.csv) · [Opening](../../results/1214-prefix-replay/long/A0/summary.json) · [Disabled](../../results/1214-prefix-replay/long/W1/summary.json) · [Restored](../../results/1214-prefix-replay/long/A1/summary.json)

## Verify the report offline

From the repository root, use Python 3.13 and an empty temporary directory. The commands check all fourteen packages, including [routed startup](../startup-1214.md), [controlled placement](../placement-1214.md) and [mixed load](../mixed-load-1214.md), and compare the regenerated CSV and SVG files byte for byte. No GPU, credentials or network access are required.

```sh
set -eu
work=$(mktemp -d)
tool=reproduce
results=results
docs=docs
for study in 1214-paired-k5 1214-single-stream 1214-profile-controls 1214-prefix-replay 1214-startup \
  1214-placement 1214-mixed-load 1214-adaptive-burst capacity-at-latency-target sustained-speculation-layouts finalist-validation \
  tuning-adaptation fixed-comparison context-1m-output2048
do
  python3 -B "$tool/verify_result_package.py" "$results/$study"
done
python3 -B "$tool/profile_report1214.py" "$results" "$work/replay"
diff -ru "$docs/replay-1214" "$work/replay"
python3 -B "$tool/report1214.py" "$results" "$work/report"
diff -ru "$docs/1214/figures" "$work/report"
python3 -B "$tool/startup1214.py" --svg "$work/historical.svg"
python3 -B "$tool/startup_report.py" --svg "$work/routed.svg"
cmp "$docs/startup-historical.svg" "$work/historical.svg"
cmp "$docs/startup-routed.svg" "$work/routed.svg"
python3 -B "$tool/placement_report.py" --svg "$work/placement.svg"
cmp "$docs/placement-1214.svg" "$work/placement.svg"
python3 -B "$tool/mixed_report.py" --svg "$work/mixed.svg"
cmp "$docs/mixed-load-1214.svg" "$work/mixed.svg"
```

Expect 27,933 completions, 969 core and 30 supplemental Engram observations (999 total), `controls-stable` for profiling and `inconclusive` for both tuning comparisons. Both directory comparisons and all four individual SVG comparisons should finish silently. The [report generator](../../reproduce/report1214.py) checks four inputs before drawing the throughput and latency charts. It reads the plotted values from `1214-paired-k5` and `1214-single-stream` and also verifies `1214-profile-controls` and `1214-prefix-replay`. These checks cannot recover raw GPU events, rerun inference or confirm service health.

See the [deployment and Engram checks](../launching-1214.md#recompute-the-deployment-and-engram-comparisons-offline) and the [profiling checks](../profile-1214.md#verify-the-controls-and-redraw-the-figure-offline). The [three-arm rehearsal](../launching-1214.md#run-a-three-arm-rehearsal) uses synthetic fixtures. It tests the harness only. The [hardware procedure](../launching-1214.md#capture-on-an-authorized-already-isolated-engine) requires separate qualification.
