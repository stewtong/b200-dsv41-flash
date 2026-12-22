<!-- register: benchmark report | reader: inference researchers | consumed: decide whether to test adaptive verification under sustained arrivals -->
# Adaptive K5 missed the 5% throughput target at 16 concurrent requests

[Repeat the test](adaptive-verification.md) · [All 1214 experiments](1214/README.md)

**At 16 concurrent requests, median paired throughput with adaptive K5 was 0.80% higher than the opening fixed run and 0.03% lower than the restored run.** The fixed runs differed by 0.90%, and background load varied. Adaptive K5 beat the first control in five of five bursts and the second in two of five. The [planned comparison](adaptive-verification.md#interpret-the-16-request-comparison) required at least 5% improvement and four wins against each control. We kept fixed K5 and skipped the scheduled-arrivals test.

DeepSeek V4.1 Flash 1214 ran on one four-GPU B200 engine with vLLM 0.35.0. Each request supplied 64,000 cold input tokens and asked the model to count upward for 2,048 output tokens. The model accepted more than 99.6% of verified draft tokens at concurrency 16. This workload gave adaptive verification little opportunity to skip checks. Results could differ for less predictable completions.

## Throughput rose 0.90% between fixed runs

Each row shows the median of five bursts with 16 simultaneous requests. Throughput counts successful output tokens from first dispatch to last completion. First text measures each request's wait from dispatch to its first nonempty content, excluding reasoning. We use the median within each burst. Nearest-rank completion p95 is the slowest of 16 requests.

| Run order | Output tokens/s | First visible text, ms | Completion p95, ms |
|---|---:|---:|---:|
| A0, fixed K5 | 2,782.4 | 4,740 | 11,772 |
| B, adaptive K5 | 2,803.3 | 4,655 | 11,683 |
| A1, fixed K5 restored | 2,799.1 | 4,663 | 11,702 |

The fixed controls differed by +0.90% in paired throughput, −1.87% in first text and −0.90% in completion p95. All three stayed inside the 5% drift limit. The change between controls was larger than the apparent throughput gain against A0.

The table gives percentage changes within each matched set, then their median and range. Positive throughput and negative latency changes favor the first run named. Medians of paired changes can differ from ratios of the medians above.

| Pair | Metric | 1 | 2 | 3 | 4 | 5 | Median | Range |
|---|---|---:|---:|---:|---:|---:|---:|---|
| A1 vs A0 | Completion p95 | −0.927 | −0.541 | −0.937 | −0.466 | −0.897 | −0.897 | −0.937 to −0.466 |
| A1 vs A0 | Throughput | +0.910 | +0.524 | +0.924 | +0.492 | +0.898 | +0.898 | +0.492 to +0.924 |
| A1 vs A0 | First text | −1.979 | −1.306 | −2.071 | −1.635 | −1.868 | −1.868 | −2.071 to −1.306 |
| B vs A0 | Completion p95 | −0.875 | −0.754 | −0.994 | −0.470 | −0.798 | −0.798 | −0.994 to −0.470 |
| B vs A0 | Throughput | +0.840 | +0.737 | +0.982 | +0.459 | +0.801 | +0.801 | +0.459 to +0.982 |
| B vs A0 | First text | −2.187 | −1.779 | −2.301 | −1.454 | −1.809 | −1.809 | −2.301 to −1.454 |
| B vs A1 | Completion p95 | +0.053 | −0.215 | −0.058 | −0.004 | +0.100 | −0.004 | −0.215 to +0.100 |
| B vs A1 | Throughput | −0.069 | +0.211 | +0.057 | −0.032 | −0.096 | −0.032 | −0.096 to +0.211 |
| B vs A1 | First text | −0.212 | −0.479 | −0.235 | +0.184 | +0.060 | −0.212 | −0.479 to +0.184 |

## Adaptive K5 skipped 0.051% of proposed tokens

Across five bursts, adaptive K5 skipped 70 of 136,910 proposed tokens. It made more drafts across requests, so it verified 40 more tokens than A0 and 10 fewer than A1 for the same 163,840 output tokens per run.

| Run | Request-level drafts | Proposed tokens | Verified tokens | Accepted tokens |
|---|---:|---:|---:|---:|
| A0 | 27,360 | 136,800 | 136,800 | 136,400 |
| B | 27,382 | 136,910 | 136,840 | 136,440 |
| A1 | 27,370 | 136,850 | 136,850 | 136,393 |

Several requests can draft in one engine iteration. In the first [scored fixed burst at 16 requests](../results/1214-adaptive-burst/A0.json), vLLM counted 5,472 drafts across 461 iterations. For equal draft-loop duration, elapsed time per request-level draft would have to fall by `100 × (1 − fixed drafts / adaptive drafts)` percent. The median across pairs was 0.073% against either control. We measured end-to-end timing only. The counts cannot establish a GPU step-time threshold or isolate the effect of skipping verification.

All three runs had a median of 10 requests running and four waiting across samples taken about every 250 ms. All 16 were running in 54 of 231 samples for A0, 52 of 230 for B and 52 of 230 for A1. The running gauge includes prefill, so exact decode batch sizes remain unknown. No preemptions occurred.

The iteration-token histogram sum rose by 5,283,840 in each run across five bursts of 16 requests. [vLLM 0.35.0](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/metrics/loggers.py#L1287-L1290) adds prompt tokens classified as locally computed to generated tokens. This sum cannot tell us how many prefix tokens the scheduler replayed or how much work the GPUs did.

## Only the 16-request bursts determined whether to continue

We shuffled widths within each of five sets, then replayed the same order, prompts and seeds on each run. All 915 scored requests in 75 bursts completed at the requested lengths with zero cache hits. Three separate warm-ups added 48 requests. Two earlier opening controls had no matching adaptive bursts and are excluded.

| Simultaneous requests | B vs A0 throughput | B vs A1 throughput | Interpretation |
|---:|---:|---:|---|
| 1 | +1.67% | −1.58% | Inconclusive. First text shifted −12.18% between controls. |
| 4 | +1.26% | −0.47% | Exploratory |
| 8 | +1.56% | +0.54% | Exploratory |
| 16 | +0.80% | −0.03% | Below the follow-up threshold |
| 32 | +0.36% | −0.11% | Exploratory |

Only `enable_adaptive_verification` changed in the [launch settings](../results/1214-adaptive-burst/workload.json). All runs used five DSpark draft tokens, greedy generation, thinking off and FULL_AND_PIECEWISE CUDA graphs. Adaptive K5 selected 74 capture sizes, adding 10, 14, 20 and 28 to the fixed list. Reported KV cache capacity was 37,762,225 tokens with adaptive and 38,341,849 with fixed K5.

The other four GPUs on the host served unrelated traffic. Median running requests on that engine at the start of each scored burst fell from 48 to 44 to 19 across the three runs. Shared host load, startup state and elapsed time could affect the comparison. The five sets within each run share one engine start. We did not test answer quality or sustained capacity.

## Recompute the comparison offline

The [request records](../results/1214-adaptive-burst/) include individual timings from each burst's local clock, counter readings relative to each run's first snapshot and sampled queue depths. [Burst summaries](../results/1214-adaptive-burst/bursts.json) include the slowest completion at every width. [Paired results](../results/1214-adaptive-burst/comparisons.json) preserve all five sets per width. From the repository root run the following commands with Python 3.13.

```sh
python3 -B reproduce/verify_result_package.py results/1214-adaptive-burst
python3 -B reproduce/adaptive_report.py
```
