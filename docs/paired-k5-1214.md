<!-- register: benchmark study | reader: inference engineer | consumed: compare matched deployments -->
# Median aggregate output rate was 28.1% higher on 1214 at eight concurrent requests

**Paired 1017 and 1214 comparison** · [1214 benchmark report](1214/README.md) · [1017 studies](1017/README.md)

On one eight-B200 node, routed Fast bursts delivered a median **1,823 output tokens/s on 1214 versus 1,423 on 1017** for eight concurrent requests with 64,000 input and 2,048 fixed output tokens each. Single-request throughput varied across repetitions, leaving the comparison inconclusive. These fixed-length bursts did not grade repetition.

Both deployments used two tensor-parallel engines with four GPUs each (TP4) and DSpark speculative decoding with five draft tokens (K5). Each used FP8 key/value (KV) cache and Engram CPU offload. The checkpoint and runtime changed together. We ran 1214 on vLLM 0.35.0 first (`C_before`), then 1017 on `0.33.0rc1.dev447+ge0d00e4b8` (`A`), then repeated fixed-output cases on 1214 (`C_restore`). The return measures drift. Time and release effects cannot be separated. See the [configuration pins](../configs/1214/releases.json).

<a name="more-concurrency-changed-the-result"></a>
## Single-request and eight-request throughput

| Cold 64K input, 2,048 output | 1017 | 1214 | 1214 return |
|---|---:|---:|---:|
| One request, output tokens/s | 417.6 | 420.7 | 448.1 |
| Eight requests, aggregate output tokens/s | 1,423.3 | 1,823.2 | 1,826.1 |
| Eight requests, first visible text, s | 2.000 | 1.483 | 1.444 |
| Eight requests, completion, s | 11.146 | 8.012 | 7.936 |

Each value is the median of three bursts. For latency, first take the median across requests from dispatch to the indicated event. For throughput, divide total output by the time from earliest dispatch to last completion. The change compares medians. All three eight-request pairs favored 1214 on throughput. When the eight-request bursts were repeated on 1214, all three throughput measurements stayed within 5% of their initial 1214 values. At that concurrency, one completion time and one decode time drifted by more than 5%. Decode ms/token estimates the time from first to last visible event divided by 2,047. [Ranges, ratios and drift](../results/1214-paired-k5/guardrails.csv) · [Individual bursts](../results/1214-paired-k5/fixed.csv)

All [120 groups](../results/1214-paired-k5/coverage.csv) account for 27,934 scheduled requests, including one failure. Four opening 8K blocks reused prefixes. Drop matching orders 1, 2, 13 and 14 across stages for cold comparisons. Each 8K case retains four natural repetitions and only two fixed repetitions, too few for the three-pair fixed-output screen. The per-stage usable column records individual eligibility. The [median table](../results/1214-paired-k5/medians.csv) applies the shared exclusions. Short natural output can distort token rates. In [mixed 60-second windows](../results/1214-paired-k5/mixed.csv) count correct tasks finished by the window end and within one or five seconds of either scheduled arrival or dispatch. The former includes client waiting.

## Four warm case medians were 22 to 41 ms slower on 1214

Each case ran once per deployment on the first engine. One cold request preceded five warm two-token answers. The table shows the median warm time to first text in milliseconds. The four differences describe case medians. Individual warm requests varied.

| API and workload | 1017 | 1214 |
|---|---:|---:|
| Chat, prose without tools | 378 | 400 |
| Chat, code loop with 24 tools | 432 | 473 |
| Responses, prose without tools | 384 | 407 |
| Responses, code loop with 24 tools | 445 | 479 |

## Separate Think replay windows measured latency and repetition

Both engines met the criteria in **13 of 14 selected windows on 1214 and 10 of 14 on 1017**. Capacity windows used direct engine requests, while fixed bursts used the routed deployment. Each engine had to finish every turn, drain within 120 seconds, avoid overload stops and meet 95th-percentile limits of 10 seconds to first output including reasoning and 30 seconds to completion. A missed turn counts as infinitely late.

In [1017 window `W2-0.144`, repeat 0](../results/1214-paired-k5/capacity.csv), the pooled completion p95 was 29.02 seconds. Engine 0 took 30.53 seconds at p95 and engine 1 took 28.17 seconds. Engine 0 exceeded the 30-second limit, so the window failed. Using pooled results alone would have counted 11 of 14 windows as passes on 1017.

One 1214 stream failed despite HTTP 200. Its paired order 42 has a usage mismatch and stays in the denominator.

Capacity p95 measures latency from dispatch. Only 1,898 of 12,872 turns per deployment have a scheduled timestamp. The 360-second load window starts 60 seconds into the group clock. The CSV field `offered_tps` divides output tokens from completed turns by 360 seconds, including tokens generated during drain. The field `delivered_tps` divides the same count by `max(360, last successful end in seconds - 60)` to include drain time. These selected loads cannot establish maximum capacity.

| Per 12,872 scheduled turns | 1017 | 1214 |
|---|---:|---:|
| Any repetition flag | 622 (4.83%) | 1,003 (7.79%) |
| Visible text flagged, including both channels | 447 | 640 |
| Reasoning only | 175 | 363 |
| Length stops | 711 | 1,119 |
| Both capped and flagged | 188 | 310 |

The replay flags each channel separately when a whitespace-normalized line of at least 24 characters occurs four times or fewer than 35% of at least 12 nonblank lines are distinct. Quotes and code can trigger it. The net increase was 381 flags overall and 188 in reasoning alone. These counts measure synthetic replay behavior. They cannot establish correctness or a failure rate in coding clients. Repeated and capped answers count toward replay throughput. [Channel counts](../results/1214-paired-k5/channels.csv) · [Totals](../results/1214-paired-k5/counts.json)

[Observation rows](../results/1214-paired-k5/observations.csv) use seconds relative to the group clock and zero-based positions. Blank values mean unavailable or inapplicable. A replica value of −1 denotes routed traffic without individual attribution. Recounting the released timings and flags does not replay prompts, regrade text or reconstruct routing. [Offline verification](launching-1214.md)
