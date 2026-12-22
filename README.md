<!-- register: repository guide | reader: inference engineer | consumed: choose a B200 layout and reproduce measurements -->
<a name="deepseek-v41-flash-1214-and-1017-on-eight-nvidia-b200-gpus"></a>
<a name="deepseek-v41-flash-inference-benchmarks-on-nvidia-b200"></a>
# Serving DeepSeek V4.1 Flash on 8× B200 with vLLM

This repository contains deployment configurations, benchmark scripts and results for DeepSeek V4.1 Flash releases 1017 and 1214. Both releases were deployed and benchmarked with vLLM on a single node with eight NVIDIA B200 GPUs. The goal was to support a 1M-token context window for coding agents.

[Preview one replica](docs/launching-1214.md#inspect-the-baseline-launch-without-starting-anything) · [Compare layouts](docs/1017/README.md#layouts-in-cold-and-warm-bursts) · [Verify results offline](#verify-the-published-results)

<a name="deployment-decisions"></a>

![The router sends interactive and batch requests to two four-GPU replicas (TP4) on one eight-GPU server. The placement test sends requests directly to replicas 0 and 1.](docs/serving-layout.svg)

The 1214 deployment used two four-GPU replicas running **vLLM 0.35.0**. Each replica used four-way tensor parallelism (TP4), fixed DSpark speculation with five draft tokens (K5), CPU Engram offload, an FP8 KV cache, prefix caching and bounded replay. The [1214 configuration](configs/1214/baseline.json) allows **1,048,576 tokens per request**, including output. The [launcher](docs/launching-1214.md) prints a command for one engine. The second endpoint and router require separate setup.

<a name="concurrency-and-batching-benchmarks"></a>
<a name="benchmark-highlights"></a>
<a name="why-did-eight-streams-start-in-groups-of-2-2-2-1-and-1"></a>
## Request placement and stream startup

In each of [six cold bursts on 1214](docs/startup-1214.md#all-six-original-bursts-split-five-to-three), the first six streams showed text in pairs and the last two started individually. The counters recorded five completions on one replica and three on the other. They did not identify which replica handled each request.

A separate placement test bypassed the router and assigned eight requests directly to the replicas. Each request had 65,536 input and 1,024 output tokens. The table compares only the direct tests because the original bursts used different input and output lengths.

| Requests per replica | Change in node output tokens/s | Extra wait until all eight streams showed text |
|---|---:|---:|
| 4 and 4 | Baseline | Baseline |
| 5 and 3 | +7.2% | 535 ms |
| 7 and 1 | −10.5% | 1,574 ms |

Compared with 4/4, the 5/3 split increased throughput in four of six blocks and delayed the last stream’s first visible text in five. The table reports median paired changes from 4/4 across the six blocks. Both clocks start at the earliest dispatch. Wait ends when the last stream shows text. Throughput counts all output tokens through the last completion. Other traffic overlapped every burst.

[See when each stream started](docs/placement-1214.svg) · [Read the placement experiment](docs/placement-1214.md) · [Inspect the six blocks](results/1214-placement/bursts.csv)

<a name="profiling-and-tuning"></a>
<a name="what-happened-inside-one-replica"></a>
## Single-replica profiling and tuning

**Sliding-window replay.** [Nsight Systems and scheduler traces](docs/profile-1214.md#why-change-sliding-window-replay) showed that vLLM scheduled 256 prefill tokens for 128 uncached tokens in each of eight warm requests. On a prefix hit, vLLM replayed one sliding window. In a separate test, disabling bounded replay missed every performance target.

**Engram offload.** Moving Engram from CPU to GPU reduced [reported KV cache capacity](docs/single-stream-tuning.md) from 38.34 million to 10.09 million tokens, a 73.7% drop.

Both experiments used one four-GPU replica on the eight-GPU server. Baseline drift made both speed comparisons inconclusive. The 1214 configuration retained CPU offload and bounded replay.

<a name="1214-improved-aggregate-throughput-at-eight-concurrent-requests"></a>
<a name="1214-versus-1017"></a>
<a name="adaptive-k5-missed-the-5-throughput-target-at-16-concurrent-requests"></a>
<a name="earlier-1017-studies"></a>
<a name="which-results-apply-to-your-workload"></a>
## Results by workload

- **Interactive and batch traffic.** With 36 batch jobs outstanding on 1214, one user’s median wait for visible text on a fresh 65,536-token prompt rose from 0.95 to 3.17 seconds. Other traffic overlapped every window. [Wait times with and without prefix reuse](docs/mixed-load-1214.md).
- **1017 vs. 1214.** Median server throughput in output tokens/s was **28.1% higher** in the [initial 1214 run](docs/paired-k5-1214.md) than in the 1017 run. Each cold burst had eight concurrent requests with thinking off, 64,000 input tokens and 2,048 fixed output tokens per request. Both vLLM and the checkpoint changed. The test order was fixed, with a repeat of 1214 to check for drift. The single-request result was inconclusive. Warm replies took longer to start on 1214 and synthetic conversations triggered more repetition flags. The tests did not measure coding success.
- **Speculative decoding.** [When K5 helped meet a 30-second deadline on 1017](docs/1017/README.md#nospec-missed-the-target-at-the-lowest-tested-loads) and [why adaptive verification missed its target on 1214](docs/adaptive-verification-1214.md).
- **Million-token requests.** [Output length on 1017](results/context-1m-output2048/report.md) and [single-stream retrieval on 1214](docs/single-stream-tuning.md). Concurrent million-token capacity remains open.

The [1017 studies](docs/1017/README.md) informed the layout and K5 decisions. The [1214 experiments](docs/1214/README.md) did not rerank layouts, isolate K5’s gain or establish maximum sustained capacity.

## Verify the published results

From the repository root with Python 3.13, check the paired comparison without GPUs or credentials.

```sh
python3 -B reproduce/verify_result_package.py results/1214-paired-k5
```

Expect JSON with 120 groups, 27,934 scheduled requests and 27,933 completions. One stream failed. The [offline walkthrough](docs/1214/README.md#verify-the-report-offline) checks all 14 packages and rebuilds selected tables and figures. The [public records](docs/publication-policy.md) support arithmetic checks. Raw responses and failure logs stay private, so the verifier cannot grade the answers again.

<a name="run-the-harness-locally"></a>
## Run the benchmarks

The [tool guide](reproduce/README.md) maps the clients and tests to their inputs. Start with a [synthetic rehearsal](docs/launching-1214.md#run-a-three-arm-rehearsal) or inspect the [live capture requirements](docs/launching-1214.md#capture-on-an-authorized-already-isolated-engine).

All measurements used vLLM. SGLang compatibility is unverified. Before adapting the clients, check [tokenization and streaming](docs/cold-burst.md) and [cache isolation](docs/mixed-load.md).

## Experiment design and execution

Stew Tong deployed the two replicas, designed the experiments, set GPU-hour budgets and acceptance criteria, and verified the results. He used coding agents to implement the tests.

## License

Stew Tong licenses the original code, including examples in the documentation, and configuration files under [Apache 2.0](LICENSE). The original prose, charts and published benchmark data use [CC BY 4.0](docs/CC-BY-4.0.txt). See [reuse and attribution](docs/licensing.md) for examples and [third-party notices](docs/third-party-notices.md) for the model card, datasets and external software.
