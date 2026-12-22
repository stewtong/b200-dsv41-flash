<!-- register: benchmark report | reader: inference engineers | consumed: compare interactive latency with batch throughput -->
<a name="the-average-percentage-increase-in-wait-exceeded-the-batch-throughput-loss-in-every-block"></a>
<a name="how-36-batch-jobs-changed-interactive-latency-on-two-b200-replicas"></a>
# Interactive latency with and without 36 batch jobs on two B200 replicas

For one user with a fresh 65,536-token prompt, the median increase in time to first visible text was **2,048 ms** across eight paired blocks. Background traffic varied between windows, so this difference includes changes in other traffic.

Measured separately, median waits were **0.95 seconds** without batch work and **3.17 seconds** with 36 batch jobs outstanding. With 87.5% prefix reuse, the corresponding medians were **0.42 and 2.64 seconds**.

[Repeat the test](mixed-load.md) · [All 1214 experiments](1214/README.md)

Across four prompt conditions, time to first visible text rose **581% for one interactive user and 409% for four** versus interactive traffic alone. Completed batch output tokens per second fell **2.08% and 2.18%**, respectively, versus batch alone. At each user count, the average percentage change in wait was positive in all eight blocks. Batch throughput fell in five of eight blocks at each user count, with three declines in common.

Each 90-second interactive window had four arrivals, each with one or four concurrent requests. We matched prompt lengths, prefix reuse and arrival offsets across windows. For each [block](../results/1214-mixed-load/blocks.csv), we averaged the four prompt conditions’ percentage changes in wait. We report the median across eight randomized blocks. Other traffic overlapped every window.

## Priming lowered typical wait but did not consistently offset contention

We verified the cache hit count on every primed request. For one user at 65,536 input tokens, priming reduced the extra delay from batch work in four blocks and increased it in four. The median paired difference was **29 ms more delay with priming** (fresh minus primed, −29 ms, range −3,459 to +2,348 ms).

![For one user at 65,536 input tokens, priming reduced the extra wait from 36 batch jobs in four blocks and increased it in four.](mixed-load-1214.svg)

[Full-size mixed-load chart](mixed-load-1214.svg)

Wait starts at client dispatch and ends at the first nonempty content delta. Role and reasoning events do not count. For groups of four, take the median of the four waits at each arrival. The [block table](../results/1214-mixed-load/blocks.csv) also reports time from earliest dispatch until everyone sees text. For four fresh long prompts under load, the median of that last-stream measure was 3,307 ms.

| Users | Input | Cached | Interactive only, ms | With batch, ms | Paired increase, ms |
|---:|---:|---:|---:|---:|---:|
| 1 | 8,192 | 0 | 233 | 2,637 | 2,404 |
| 1 | 8,192 | 7,168 | 373 | 2,378 | 2,172 |
| 1 | 65,536 | 0 | 946 | 3,171 | 2,048 |
| 1 | 65,536 | 57,344 | 420 | 2,640 | 2,199 |
| 4 | 8,192 | 0 | 310 | 2,709 | 2,399 |
| 4 | 8,192 | 7,168 | 373 | 1,646 | 1,273 |
| 4 | 65,536 | 0 | 1,411 | 2,220 | 476 |
| 4 | 65,536 | 57,344 | 555 | 1,791 | 1,358 |

Each column gives a median across eight blocks. Compute changes within each block before taking their median. For example, the paired increase for four fresh long prompts was 476 ms even though the two column medians differ by 809 ms.

<a name="which-predictions-held"></a>
## Paired latency and throughput comparisons

Let D equal the increase in wait when batch work is present. Positive values support each prediction. The table reports the median and full range of paired contrasts. Each row has eight usable pairs.

| Contrast | One user | Positive | Four users | Positive |
|---|---:|---:|---:|---:|
| H1. Long minus short D, fresh (ms) | −489 [−4,692, +2,116] | 3/8 | −853 [−2,454, +81] | 1/8 |
| H2. Fresh minus primed D, short (ms) | −152 [−1,602, +2,326] | 4/8 | +1,225 [−826, +3,151] | 6/8 |
| H2. Fresh minus primed D, long (ms) | −29 [−3,459, +2,348] | 4/8 | −163 [−1,942, +1,746] | 2/8 |
| H3. Wait increase minus throughput loss (percentage points) | +572 [328, 1,111] | 8/8 | +408 [83, 553] | 8/8 |

The 8,192-token scheduling budget implies at least eight prefill iterations for a fresh long prompt and one for a fresh short prompt. The longer prompt did not consistently incur a larger penalty. With 8,192 uncached tokens in both cases, the primed long prompt had a smaller D than the fresh short prompt in four of eight single-user blocks and seven of eight four-user blocks. Replica placement and changing background work limit attribution. These timings cannot separate queueing from GPU prefill.

## Cache isolation changed the experiment

We excluded the first attempt. All 618 batch completions recorded in its third window reported 8,064 cached tokens out of 8,192 despite fresh salts. In a separate probe with identical prompts and a changed salt, the path through vLLM Router v0.1.14 again returned 8,064 cached tokens. The direct engine and observer-only paths returned zero.

Before restarting all eight blocks, we changed the prompt seed and rotated the first padding word between windows. This sacrifices byte-identical text across matched windows. The rest of each prompt, rendered length, arrival offsets and routing keys stayed matched. Each prime changed the suffix exactly at the target boundary and shared the scored turn's salt and routing key.

### How Router versions handle cache salts

**Router v0.1.14 dropped `cache_salt` on streaming chat requests. Router v0.1.18.1 preserved it.** All eight [B200 mixed-load blocks](../results/1214-mixed-load/workload.json) used v0.1.14.

We compared the versions separately on one vLLM 0.35.0 CPU backend with a synthetic model and 128-token cache blocks. Each Router used `consistent_hash` with one worker. Starting cold on each path, we sent the same 8,192-token prompt three times to `/v1/chat/completions`, holding the session fixed and changing only the salt. Streaming usage reported these cached token counts.

| Path | First request (A) | New salt (B) | Repeat (B) |
|---|---:|---:|---:|
| Direct to vLLM | 0 | 0 | 8,064 |
| Router v0.1.14 | 0 | 8,064 | 8,064 |
| Router v0.1.18.1 | 0 | 0 | 8,064 |

Reversing the path order with fresh salts gave the same counts. In a separate forwarding test, a mock backend received no `cache_salt` on either v0.1.14 request and the original value on all four v0.1.18.1 requests. [Router PR #162](https://github.com/vllm-project/router/pull/162) added support for forwarding unrecognized chat request fields.

## Coverage and sensitivity

Two four-GPU B200 replicas served DeepSeek V4.1 Flash 1214 with [fixed K5](../configs/1214/baseline.json). All 320 interactive turns, 160 primes and 15,998 batch jobs reached their requested lengths. Every batch job and fresh turn reported zero cache hits. Each of the 24 loaded windows had 36 batch jobs in flight at both scoring boundaries. The largest interactive dispatch lag was 5.5 ms or less.

We counted output tokens from batch jobs that finished in each 90-second interval. For jobs crossing a boundary, the [window data](../results/1214-mixed-load/windows.csv) allow either a gain or a loss in tokens generated within the interval in seven of eight blocks at each user count. Exact batch-only generation counters were unavailable on the shared service. Even under the largest possible throughput loss within those bounds, the percentage increase in wait exceeded the loss by over 72 percentage points in every block.

A separate 64-output-token telemetry probe overlapped the first batch-only window. Omitting block 1 left H3 positive in all seven remaining blocks for both user counts.

We observed 571 to 729 other requests overlapping each batch window and 733 to 1,016 in windows without batch work. These counts come from completed requests. They can miss unfinished work and cannot establish comparable background arrival rates. The observed differences include any effects of changing background traffic.

We measured synthetic requests on one vLLM deployment. These data cannot establish tail latency or the best routing policy. To repeat the comparison on SGLang, adapt the [client and cache checks](mixed-load.md) and match the arrival schedule and prompt conditions. We did not test SGLang.

## Reproduce the comparison

See the [driver and metric definitions](mixed-load.md), [request rows](../results/1214-mixed-load/requests.csv) and [workload pins](../results/1214-mixed-load/workload.json). From the repository root, regenerate the figure and check the block calculations offline.

```sh
python3 -B reproduce/mixed_report.py --svg mixed-load.svg
```
