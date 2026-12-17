<!-- register: repository guide | reader: inference engineer | consumed: choose a B200 configuration and verify its measurements -->
# DeepSeek V4.1 Flash 1214 and 1017 on eight NVIDIA B200 GPUs

For 1214 on one eight-B200 host, use two replicas with four-way tensor parallelism (TP4) and vLLM 0.35.0. The [tested configuration](configs/1214/baseline.json) uses static DSpark speculative decoding with five draft tokens (K5), CPU Engram offload, FP8 key/value (KV) cache, prefix caching and bounded replay. Each engine uses chunked prefill with an 8,192-token batch budget. Input and output together can total 1,048,576 tokens per request.

[1214 benchmark report](docs/1214/README.md) · [Pinned launch guide](docs/launching-1214.md#inspect-the-baseline-launch-without-starting-anything) · [Verify offline without GPUs](docs/1214/README.md#verify-the-report-offline) · [1017 studies](docs/1017/README.md)

## 1214 improved aggregate throughput at eight concurrent requests

**[Paired 1017 and 1214 comparison](docs/paired-k5-1214.md).** At eight concurrent requests, 1214 delivered **28.1% more output tokens/s** than 1017. Single-request throughput was inconclusive. Both the checkpoint and vLLM changed. Each routed Fast request used 64,000 cold input tokens and 2,048 fixed output tokens.

| Concurrent requests across two engines | 1214 first, output tokens/s | 1017, output tokens/s | 1214 restored, output tokens/s |
| ---: | ---: | ---: | ---: |
| 1 | 420.7 | 417.6 | 448.1 |
| 8 | 1,823.2 | 1,423.3 | 1,826.1 |

The table shows medians over [three bursts](results/1214-paired-k5/fixed.csv). Each burst rate divides all output tokens by the time from first dispatch to last completion. The change compares the first 1214 run with 1017 before rounding. The restored run checks drift.

In [four warm cases](docs/paired-k5-1214.md#four-warm-case-medians-were-22-to-41-ms-slower-on-1214), median time to first visible text rose 22 to 41 ms. [Separate synthetic Think replays](docs/paired-k5-1214.md#separate-think-replay-windows-measured-latency-and-repetition) flagged repetition on 1,003 turns (7.79%) on 1214 and 622 (4.83%) on 1017, out of 12,872 scheduled turns each. One 1214 stream failed and remains in the denominator. These flags do not measure task accuracy.

**Measured on 1214.** Keep CPU offload and bounded replay enabled. [GPU-resident Engram](docs/single-stream-tuning.md) reduced reported KV capacity by 73.7%. [Disabling bounded replay](docs/profile-1214.md#disabling-bounded-replay-missed-every-target) missed every performance target. Control drift made both speed comparisons inconclusive. Each test used one four-GPU engine on an eight-GPU host. Standalone four-GPU performance remains unmeasured.

## Earlier 1017 studies

**Inherited from 1017.** The [1017 capacity study](results/capacity-at-latency-target/report.md) informed the TP4 and K5 choices. The [six studies](docs/1017/README.md#studies) cover latency targets, multi-turn load, K5 validation, tuning, layout comparisons and million-token inputs. K5 versus no speculation, relative layout performance and maximum sustained capacity remain unmeasured on 1214.

## Verify the published results

From the repository root, use Python 3.13 for the [full 1214 walkthrough](docs/1214/README.md#verify-the-report-offline), including [profiling and replay](docs/profile-1214.md#verify-the-controls-and-redraw-the-figure-offline). The commands below check arithmetic and file hashes for the paired and Engram comparisons and all six 1017 packages.

```sh
python3 -B reproduce/verify_result_package.py results/1214-paired-k5
python3 -B reproduce/verify_result_package.py results/1214-single-stream
python3 -B reproduce/verify_result_package.py results/capacity-at-latency-target
python3 -B reproduce/verify_result_package.py results/sustained-speculation-layouts
python3 -B reproduce/verify_result_package.py results/finalist-validation
python3 -B reproduce/verify_result_package.py results/tuning-adaptation
python3 -B reproduce/verify_result_package.py results/fixed-comparison
python3 -B reproduce/verify_result_package.py results/context-1m-output2048
```

These checks use recorded results without running inference or rescoring answers. Raw responses, failure logs and interrupted attempts remain private. The public records identify the original producer code by content hash.

## Run the harness locally

The fixtures exercise streaming, persistence, interruption and recovery with synthetic clocks and bind ephemeral loopback ports. Use fresh output paths outside the checkout.

```sh
python3 -B reproduce/campaign.py plan --plan docs/comparison-contract.md --output /tmp/dsv41-ledger.json
python3 -B reproduce/campaign.py fixture --output /tmp/dsv41-fixture
python3 -B reproduce/verify_fixture.py /tmp/dsv41-fixture
python3 -B reproduce/campaign.py fixture-burst --output /tmp/dsv41-fixture-burst
python3 -B -m unittest discover -s tests -v
```

`reproduce/launcher.py` renders the digest-pinned Docker and router arguments for a layout without starting any process. Live 1017 runs require the setup in the [reproduction notes](docs/reproduction-notes.md). The [publication policy](docs/publication-policy.md) explains what stays outside Git.
