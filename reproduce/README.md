<!-- register: tool guide | reader: benchmark contributor | consumed: run a check or choose a client -->
# Reproduce a measurement or run a benchmark

Run commands from the [repository root](../README.md). The full archive walkthrough and test suite use Python 3.13 and the standard library. The [1214 launch guide](../docs/launching-1214.md) also covers offline examples tested with Python 3.12. Some older plotting tools have [separate dependencies](report-requirements.txt).

## Check a result without a server

| Task | Input and entry point | Expected result |
|---|---|---|
| Verify the upgrade | [Paired check](../README.md#verify-the-published-results) using [verify_result_package.py](verify_result_package.py) | 27,933 completed requests out of 27,934 scheduled |
| Check the full archive | [Offline walkthrough](../docs/1214/README.md#verify-the-report-offline) using all 14 packages under [results](../results/) | Package checks pass and the regenerated CSV and SVG files match the named originals |
| Inspect the 1214 launch | [Preview](../docs/launching-1214.md#inspect-the-baseline-launch-without-starting-anything) using [launch_1214.py](launch_1214.py) | One four-GPU Docker command and a separate capture template |
| Test the recorder | [Three-run fixture](../docs/launching-1214.md#run-a-three-arm-rehearsal) using [benchmark_1214.py](benchmark_1214.py) | 323 observations per run and a `fixture-only` result |
| Try Chat replay | [Synthetic tests or your own logs](../docs/launching-1214.md#replay-a-recorded-chat-completions-comparison-without-gpus) using [chat_replay1214.py](chat_replay1214.py) | Tests exercise both controls. With your own export, compare the recomputed analysis with `analysis.json`. |

The archived `1214-single-stream` study contains token-ID measurements. The Chat replay needs a different export with the same directory name outside `results/`. A zero exit status from a verifier means the recorded data passed its checks. It says nothing about the health of a running server.

## Choose a client for a live test

These clients send requests. Read the linked guide first for model settings, authentication and data handling. The examples use vLLM. If you adapt them to SGLang, check token counts, thinking controls, cache isolation and streaming usage before comparing results.

| Question | Client | What to supply |
|---|---|---|
| When does each stream show text? | [cold_burst.py](cold_burst.py) | [A Chat Completions server with chat-aware tokenization](../docs/cold-burst.md) |
| Does the replica split matter? | [placement1214.py](placement1214.py) | [Two directly addressable endpoints](../docs/placement-1214.md#run-on-two-replicas). Independent attribution also needs a server-side observer. |
| How much does batch traffic delay a user? | [mixed_rerun.py](mixed_rerun.py) | [One endpoint and a fresh output directory](../docs/mixed-load.md). Check cache hits through the router first. |
| Does adaptive verification help? | [adaptive_burst.py](adaptive_burst.py) | [One isolated engine across three starts](../docs/adaptive-verification.md). The operator changes the configuration. |
| How fast is one engine at long context? | [benchmark_1214.py](benchmark_1214.py) | [A qualified local engine and capture inputs](../docs/launching-1214.md#capture-on-an-authorized-already-isolated-engine) |

The [1017 layout study](../docs/1017/README.md#studies) records the older configurations and dependencies. Some capture tools, including [operational_authority.py](operational_authority.py), expect private operator files. The public offline workflow does not require them.

## Test the 1017 harness locally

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

The final command runs the repository’s [unit tests](../tests/). For the prerequisites to run the original layout experiment, see [reproduction notes](../docs/reproduction-notes.md).
