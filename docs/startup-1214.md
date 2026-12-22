# The last of eight long prompts on B200 showed text after 2.77 to 4.35 seconds

In the [controlled follow-up](placement-1214.md), a 5/3 split increased whole-burst output throughput by 7.2% but added 535 ms to the wait for the last stream’s first visible text. Both figures are median paired changes from 4/4 across six blocks.

In six bursts of eight long prompts on DeepSeek V4.1 Flash 1214, the replica that received more requests produced the last visible start in all four uneven bursts. In each of the two balanced bursts, the eight streams started in four pairs. With seven on one replica, the first two starts were close together and the remaining six came from that same busy replica.

![Blue dots mark first visible text on replica 0 and orange dots on replica 1. In all four uneven bursts, the replica assigned more requests produced the last start.](startup-routed.svg)

[Full-size routed timelines](startup-routed.svg)

Each point represents one request. Read time horizontally from the first dispatch in that burst. The upper row in each burst is replica 0. The lower row is replica 1.

| Block | Requests on replicas 0 / 1 | Dispatch spread (ms) | First visible text on earliest stream (ms) | First visible text on last stream (ms) | Gap (ms) | Output tokens/s |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 4 / 4 | 2.56 | 957 | 2,868 | 1,912 | 1,390 |
| 2 | 3 / 5 | 1.32 | 907 | 3,326 | 2,419 | 1,436 |
| 3 | 6 / 2 | 1.70 | 895 | 3,927 | 3,032 | 1,175 |
| 4 | 4 / 4 | 3.57 | 880 | 2,769 | 1,889 | 1,485 |
| 5 | 1 / 7 | 2.43 | 883 | 4,352 | 3,469 | 974 |
| 6 | 5 / 3 | 4.02 | 879 | 3,289 | 2,410 | 1,254 |

Subtract the earliest dispatch from each first nonempty content event. The gap is the last start minus the first, calculated before rounding. Output tokens/s divides all 8,192 output tokens by elapsed time from earliest dispatch to final stream completion. The six single-request controls had a median visible wait of 879 ms. At width eight, the median first start was 889 ms and the median last start was 3,307 ms.

Within each burst, sort the starts on each replica separately. The 36 adjacent gaps had a median of 586 ms. Block 6 reproduced the three pairs and two single starts. The final two came from replica 0. Block 2 also split five to three, but one replica started its first stream 713 ms later than the other. The split alone cannot predict the exact grouping.

## What the measurements can explain

We sent a [seeded synthetic workload](cold-burst.md) through the existing node-local router on December 21, 2026 UTC. Two vLLM 0.35.0 replicas each used four B200 GPUs, DSpark with five draft tokens, FP8 KV cache and an 8,192-token batch budget with chunked prefill. The [configuration](../configs/1214/baseline.json) stayed fixed. Six blocks alternated the order of one and eight simultaneous requests after an eight-request warmup. All 54 scored requests completed with 65,536 input tokens, 1,024 output tokens, thinking off and zero reported cached tokens. Prefix caching remained enabled.

Each request carried a fresh session ID. A server-side observer matched each ID to one completed request on a known replica and checked token counts. The [CSV](../results/1214-startup/requests.csv) retains the replica index and time from the observer finishing the body read to the first visible delta in seconds. The client and observer measure separate intervals. Neither measures the instant the engine generated its first token.

Other traffic [overlapped every burst](../results/1214-startup/overlap.csv). We let the router choose placement. These observations cannot isolate queueing, prefill scheduling or a routing policy effect. When investigating a slow last start, plot per-replica arrivals before inferring a prefill bottleneck from aggregate prompt throughput.

## All six original bursts split five to three

In the six earlier cold bursts, the first visible text arrived in groups of **2, 2, 2, 1 and 1**. Dispatch took less than 18 ms. The last stream showed text 2.07 to 2.09 seconds after the first.

![Each of the six historical bursts had three pairs of starts followed by two single starts. Individual replica assignments were unavailable.](startup-historical.svg)

[Full-size historical timelines](startup-historical.svg) · Initial and repeat refer to `C_before` and `C_restore`. The numbers give the run order within each stage.

The [paired K5 study](paired-k5-1214.md) used nominal 64,000-token inputs, 2,048 output tokens and thinking off. Its [per-engine counter deltas](../results/1214-startup/historical-counts.csv) show five successful completions and 10,240 output tokens on replica 0, three completions and 6,144 tokens on replica 1 in every burst. The historical request rows lack individual placement. Block 6 shows how that split can produce the pattern. Different prompt lengths, output budgets and background traffic limit direct timing comparisons.

## Reproduce the timing from the published rows

Run from the repository root with Python 3.13. The commands need no GPU or model access.

```sh
python3 -B reproduce/verify_result_package.py results/1214-paired-k5
python3 -B reproduce/verify_result_package.py results/1214-startup
python3 -B reproduce/startup1214.py --svg historical.svg
python3 -B reproduce/startup_report.py --svg routed.svg
```

The scorer selects the fixed `64000-c8` rows in `C_before` and `C_restore` from [coverage](../results/1214-paired-k5/coverage.csv) and joins [observations](../results/1214-paired-k5/observations.csv) by stage and order. Each dot shows a stream's first nonempty content relative to the earliest dispatch in its burst. Vertical offsets separate nearby dots. The chart uses the client clock. Server generation can precede visible text.

Sort the eight starts in each burst and subtract consecutive timestamps before rounding. In the six original paired K5 bursts, gaps after starts 1, 3 and 5 ranged from 11 to 57 ms. The other gaps ranged from 476 to 542 ms. The scorer reports every gap for new workloads.
