<!-- register: benchmark study | reader: inference engineer | consumed: evaluate Engram placement on one engine -->
# Keep Engram CPU offload enabled on 1214

**Measured on 1214** · [1214 benchmark report](1214/README.md)

Moving Engram from CPU to GPU reduced reported key/value cache capacity by 73.7%, from 38.34 million to 10.09 million tokens. Control drift made the speed comparison **inconclusive**. On one engine with 64K input and 2,048 output tokens, the median cold single-stream decode rate was 10.21% higher than the opening control and 8.22% higher than the closing control. Only the comparison with the opening control met the 10% decode target.

For matched bursts, the median percentage change in decode rate was +0.43% against the opening control and −2.18% against the closing control. This calculation compares each pair of bursts before taking the median.

One 1214 engine used four B200s on an eight-GPU host while the other served traffic. The original (A0) and restored (A1) settings used Engram CPU offload. The candidate (E1) changed only `--engram-config` to `{"cpu_offload":false}`. All three used vLLM 0.35.0 with five speculative draft tokens. The [observed settings](../results/1214-single-stream/profiles.json) include the candidate's recorded startup interval of 1,588.8 seconds. Comparable control startup intervals and exact memory peaks are unavailable.

| Input / output, measured quantity | Original | GPU resident | Restored |
|---|---:|---:|---:|
| Cold 64K / 2,048, decode tokens/s | 573.46 | 632.00 | 583.99 |
| Cold 64K / 2,048, output tokens/s | 498.98 | 543.68 | 507.77 |
| Cold 64K / 2,048, first text ms | 534.34 | 527.93 | 528.62 |
| Warm 192K / 512, first text ms | 64.28 | 57.14 | 58.20 |
| Cold 64K / 2,048, 4 streams, tokens/s | 1,144.39 | 1,156.99 | 1,140.42 |
| Cold 64K / 2,048, 8 streams, tokens/s | 1,573.51 | 1,583.37 | 1,567.51 |
| Warm 64K / 512, 4 streams, tokens/s | 1,538.03 | 1,543.20 | 1,498.69 |
| Warm 64K / 512, 8 streams, tokens/s | 2,422.01 | 2,491.08 | 2,419.52 |
| Cold 1,024,000 / 128, first text s | 12.13 | 12.08 | 12.11 |

Each row shows medians over ten bursts, one stream unless indicated. K means 1,000. First text runs from dispatch to visible content. Decode divides output tokens minus one by elapsed time from first to last text. Both use within-burst medians. Aggregate output rate divides all output by time from earliest dispatch to last terminal marker. The decision uses changes in medians. [All 52 comparisons](../results/1214-single-stream/metrics.csv) · [Counts and ranges](../results/1214-single-stream/ranges.csv)

![First-text latency, decode rate, throughput and KV capacity for three Engram settings. GPU-resident Engram reduced reported KV capacity by 73.7% from the initial CPU control.](../results/1214-single-stream/engram.svg)

[Full-size Engram comparison](../results/1214-single-stream/engram.svg)

A [separate sliding-window replay experiment](profile-1214.md) kept CPU offload enabled and excluded all interrupted comparisons.

## Control drift exceeded the limit

A candidate needed the same gain against both controls, either 10% higher cold 64K decode or output rate, 15% lower cold 64K first text, or 10% lower warm 192K first text. Other primary losses could reach 5%, concurrent throughput losses 10%. None exceeded those loss limits. Warm 192K first text fell 9.46% between controls, exceeding the 5% drift limit. [Decision and paired changes](../results/1214-single-stream/core/comparison.json)

Each setting has 320 timed requests in 120 bursts plus three checks. The checks cover 1,024,032 input tokens, 1,048,448 with 128 reserved for output, and an independent 8K request. Separately, all 30 cold single-stream retrievals at 1,024,000 input and exactly 128 output tokens returned the three planted codes in order on the first line. None triggered the adjacent eight-word repetition test. See the [original](../results/1214-single-stream/long/A0/summary.json), [candidate](../results/1214-single-stream/long/E1/summary.json) and [restored](../results/1214-single-stream/long/A1/summary.json) summaries. The ceiling includes input and output. This test establishes neither concurrent million-token capacity nor standalone four-GPU host performance.

In each long package, count `rows.json` entries with `first_line_ok: true` to reproduce the `retrieved` total in `summary.json`. All ten passed per setting. The shared recorder sets the row field `retrieved` to zero for every fixed-length request. It uses that field only for the separate qualification checks. The long verifier scores the first line independently.

Keyed tool checks failed before closing-control timing and after service restoration. The checks passed in fresh sessions, and the cause of the earlier failures remains unknown. No scored block was repeated. Offline checks verify recorded timing and outcomes. Verifying retrieval content, tools and feature checks independently requires inference or the original private evidence. [Reproduction guide](launching-1214.md)
