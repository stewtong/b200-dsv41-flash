<!-- register: repository guide | reader: inference engineer | consumed: choose a B200 configuration and verify its measurements -->
<a name="deepseek-v41-flash-1214-and-1017-on-eight-nvidia-b200-gpus"></a>
# DeepSeek V4.1 Flash inference benchmarks on NVIDIA B200

With 36 batch jobs outstanding, median time to first visible text for one fresh 65,536-token prompt rose from **0.95 to 3.17 seconds**. Across four prompt conditions, waits rose **581% for one user and 409% for four** versus interactive traffic alone. Completed batch output tokens per second fell **2.08% and 2.18%**, respectively, versus batch traffic alone.

We sent four groups of one or four interactive requests per 90-second interactive window. In each block we averaged the four conditions’ percentage changes in wait, giving each equal weight. We report the median changes across eight randomized blocks on DeepSeek V4.1 Flash 1214 with vLLM 0.35.0 and two four-GPU B200 replicas. Other traffic overlapped every window.

## Concurrency and batching benchmarks

| Experiment | Finding | Links |
|---|---|---|
| Mixed interactive and batch traffic | With 36 batch jobs outstanding, time to first visible text rose 581% for one user versus interactive traffic alone. | [Report](docs/mixed-load-1214.md) · [Data](results/1214-mixed-load/blocks.csv) · [Reproduce](docs/mixed-load.md) |
| Replica placement | Compared with 4/4, a 5/3 split raised output throughput by 7.2% and delayed the last stream’s first visible text by 535 ms. | [Report](docs/placement-1214.md) · [Data](results/1214-placement/bursts.csv) |
| Concurrent startup | In all six original bursts of eight requests, first visible text arrived in groups of **2-2-2-1-1**. | [Report](docs/startup-1214.md#all-six-original-bursts-split-five-to-three) · [Data](results/1214-paired-k5/observations.csv) |
| Adaptive verification | At 16 concurrent requests on one four-GPU engine, adaptive K5 missed the 5% throughput target against both fixed K5 runs. | [Report](docs/adaptive-verification-1214.md) · [Data](results/1214-adaptive-burst/comparisons.json) · [Reproduce](docs/adaptive-verification.md) |

[1214 report](docs/1214/README.md) · [1017 studies](docs/1017/README.md) · [Verify offline](#verify-the-published-results) · [Launch guide](docs/launching-1214.md#inspect-the-baseline-launch-without-starting-anything)

## Benchmark highlights

- **Splitting eight cold requests 5/3 instead of 4/4 increased output throughput by 7.2% but added 535 ms (18.9%) to the wait for the last stream’s first visible text.** These are median paired changes across six [matched blocks](docs/placement-1214.md) on 1214. Throughput rose in four blocks and the wait grew in five. Other traffic overlapped every burst.
- **At 7/1, both metrics worsened.** Compared with 4/4, throughput fell 10.5% and the last stream’s first visible text arrived 1,574 ms later by median paired change. The [controlled experiment](docs/placement-1214.md) assigned requests directly to replicas. The [routed study](docs/startup-1214.md) recorded the placements chosen by the router.
- **Throughput at eight concurrent requests.** The [1214 deployment](docs/paired-k5-1214.md) delivered **28.1% higher median node throughput** than 1017 in cold bursts with thinking off. Each request used 64,000 input and 2,048 fixed output tokens. Both the checkpoint and vLLM changed. Single-request throughput was inconclusive.
- **Turn completion under load.** In a [separate test on 1017](results/capacity-at-latency-target/report.md#k5-against-nospec), DSpark speculative decoding with five draft tokens (K5) finished **503 of 504 turns within 30 seconds**, compared with **392 of 504** without speculation. One four-GPU engine per configuration replayed identical inputs with thinking enabled. The engine without speculation was overloaded, so the comparison includes queueing time.

## Adaptive K5 missed the 5% throughput target at 16 concurrent requests

In a [separate test on one four-GPU engine](docs/adaptive-verification-1214.md), adaptive verification with five draft tokens (K5) changed median paired output throughput by **+0.80%** against the opening fixed K5 run and **−0.03%** against the restored run. The fixed runs differed by +0.90%. Adaptive verification skipped 70 of 136,910 proposals on this synthetic counting task.

## Deployment decisions

We kept [two replicas with four GPUs each](docs/1017/README.md#studies) and K5 for 1214. On 1017, this layout led the cold single-request tests from 8K through 512K input with speculation disabled. In the [side-by-side load tests](docs/1017/README.md#nospec-missed-the-target-at-the-lowest-tested-loads), the K5 engine met the 30-second target for 95th-percentile completion time at loads where the engine without speculation missed it. We have yet to compare layouts, isolate the K5 gain or establish maximum sustained capacity on 1214.

Each [1214 engine](configs/1214/baseline.json) used four-way tensor parallelism (TP4), CPU Engram offload, an FP8 key/value (KV) cache, prefix caching and bounded replay. The combined input and output limit was **1,048,576 tokens per request**. Chunked prefill processed up to 8,192 tokens per batch.

<a name="1214-improved-aggregate-throughput-at-eight-concurrent-requests"></a>
## 1214 versus 1017

We ran 1214 on vLLM 0.35.0, then 1017 on `0.33.0rc1.dev447+ge0d00e4b8`, then restored 1214 to check for drift. This fixed order leaves time and release effects intertwined.

| Cold bursts of eight requests | 1214 first | 1017 | 1214 restored |
| --- | ---: | ---: | ---: |
| Node output tokens/s | 1,823.2 | 1,423.3 | 1,826.1 |
| Time to first visible text (s) | 1.483 | 2.000 | 1.444 |
| Time to completion (s) | 8.012 | 11.146 | 7.936 |

Each cell shows the median of [three routed bursts](results/1214-paired-k5/fixed.csv) at the input and output lengths above. Throughput divides all output tokens by the time from first dispatch to last completion. Latency uses the median across requests within each burst. The 28.1% gain compares the opening 1214 run with 1017 before rounding.

At eight requests, median throughput changed by 0.16% between the two 1214 runs. At one request, [the return shifted by 6.52%](docs/1214/README.md#the-1214-deployment-delivered-more-output-at-eight-concurrent-requests), larger than the initial difference between releases.

**Warm requests behaved differently.** In [four interactive cases](docs/paired-k5-1214.md#four-warm-case-medians-were-22-to-41-ms-slower-on-1214) on one engine, median time to first visible text rose by 22 to 41 ms on 1214. The case medians ranged from 378 to 445 ms on 1017 and 400 to 479 ms on 1214.

**Task quality remains open.** [Synthetic replays with thinking enabled](docs/paired-k5-1214.md#separate-think-replay-windows-measured-latency-and-repetition) flagged repetition on 1,003 turns (7.79%) on 1214 and 622 (4.83%) on 1017 out of 12,872 scheduled turns each. One failed 1214 stream remains in the denominator. The detector can flag repeated code as well as loops. These runs did not measure coding task success.

## Profiling and tuning

We kept CPU offload and bounded replay enabled on 1214.

- [Moving Engram to the GPU](docs/single-stream-tuning.md) reduced reported KV cache capacity by 73.7%.
- [Nsight Systems traces](docs/profile-1214.md) showed 256 scheduled prefill tokens for 128 uncached tokens in eight warm traces. In a separate unprofiled benchmark, [disabling bounded replay](docs/profile-1214.md#disabling-bounded-replay-missed-every-target) missed every performance target.

In both experiments, baseline drift prevented a firm conclusion about speed. Each test used one four-GPU engine on the eight-GPU host. Standalone four-GPU performance remains unmeasured.

## Experiment design and execution

Stew Tong, deployment and experiment lead

I deployed the two replicas, designed the experiments, set GPU-hour budgets and acceptance criteria, and verified the results. I used coding agents to implement the tests.

## Verify the published results

From the repository root with Python 3.13, check the paired comparison without GPUs or credentials.

```sh
python3 -B reproduce/verify_result_package.py results/1214-paired-k5
```

The [full offline walkthrough](docs/1214/README.md#verify-the-report-offline) verifies all fourteen result packages and rebuilds the CSV tables and SVG figures byte for byte. These checks use recorded results without running inference or rescoring answers. The [publication policy](docs/publication-policy.md) keeps raw responses, failure logs and interrupted attempts private. Public records identify the original producer code by content hash.

<a name="run-the-harness-locally"></a>
## Run the benchmarks

For 1214, [inspect the pinned launch command](docs/launching-1214.md#inspect-the-baseline-launch-without-starting-anything) or [rehearse the capture with synthetic inputs](docs/launching-1214.md#run-a-three-arm-rehearsal). [Live capture](docs/launching-1214.md#capture-on-an-authorized-already-isolated-engine) requires a qualified, isolated engine.

Run the 1017 fixtures from the repository root. They use temporary loopback ports to test streaming, persistence, interruption and recovery. The single-request fixture records fixed timestamps. The burst fixture measures elapsed time with the local monotonic clock and deliberately checks one response against a wrong answer. Expect one valid request out of two.

```sh
(
  set -eu
  work=$(mktemp -d)
  test -n "$work"
  python3 -B reproduce/campaign.py plan --plan docs/comparison-contract.md --output "$work/ledger.json"
  python3 -B reproduce/campaign.py fixture --output "$work/fixture"
  python3 -B reproduce/verify_fixture.py "$work/fixture"
  python3 -B reproduce/campaign.py fixture-burst --output "$work/fixture-burst"
  python3 -B -m unittest discover -s tests -v
)
```

## Earlier 1017 studies

The [six 1017 studies](docs/1017/README.md#studies) cover latency targets, multi-turn load, K5 validation, tuning, layout comparisons and million-token inputs. The [four-layout guide](docs/frozen-configurations.md) shows how to print Docker and router arguments without starting a process. Read the [1017 reproduction prerequisites](docs/reproduction-notes.md) before attempting a live run.
