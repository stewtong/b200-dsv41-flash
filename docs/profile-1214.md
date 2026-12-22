<!-- register: benchmark study | reader: inference engineer | consumed: assess profiling and replay on one engine -->
<a name="warm-prefixes-left-128-uncached-tokens-and-scheduled-256-on-four-b200s"></a>
# Profiling DeepSeek V4.1 Flash 1214 with Nsight Systems on B200

**Measured on 1214** · [1214 benchmark report](1214/README.md)

**Keep bounded replay enabled on this 1214 engine.** Eight warm Nsight Systems traces showed 256 scheduled prefill tokens for 128 uncached tokens. In the [separate benchmark](#disabling-bounded-replay-missed-every-target), disabling replay missed every performance target. Control drift made the result inconclusive.

## The original engine before and after profiling

Both columns describe the same settings with profiling off. First text is the interval from dispatch to the first nonempty text. Decode divides output tokens minus one by the interval from first to last text. Output rate divides all output tokens by time from the first dispatch to the last terminal event. The table shows ten-burst medians. K means 1,000 input tokens. Cold 64K requests generate 2,048 tokens and warm requests generate 512.

| Metric | Before | Restored | Drift |
|---|---:|---:|---:|
| Cold 64K first text, ms | 534.06 | 532.77 | −0.24% |
| Cold 64K decode, tokens/s | 558.02 | 576.28 | +3.27% |
| Cold 64K output, tokens/s | 487.32 | 501.30 | +2.87% |
| Warm 192K first text, ms | 63.25 | 61.50 | −2.78% |
| Cold 64K output, 4 streams, tokens/s | 1,160.75 | 1,154.02 | −0.58% |
| Warm 64K output, 4 streams, tokens/s | 1,540.15 | 1,569.79 | +1.92% |
| Cold 64K output, 8 streams, tokens/s | 1,577.30 | 1,599.87 | +1.43% |
| Warm 64K output, 8 streams, tokens/s | 2,463.32 | 2,454.65 | −0.35% |

![Medians and ranges across ten bursts per control. All eight medians stayed within the 5% drift limit before and after profiling.](replay-1214/controls.svg)

[Full-size profiling controls](replay-1214/controls.svg)

[Counts and ranges](replay-1214/decision-metrics.csv) use whole bursts for concurrent output. Drift is the percentage change from the opening median to the closing median. The absolute limit was 5%. Neither single-engine numbers nor this drift test establish whole-service throughput, significance, task completion or model quality.

<a name="why-change-sliding-window-replay"></a>
## Sliding-window replay and prefill scheduling

All eight warm requests traced with Nsight Systems reported 128 input tokens outside the cache, but the scheduler issued 256 prefill tokens. On a [local prefix hit](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/sched/scheduler.py#L1370-L1375), vLLM 0.35.0 [rewinds the cached prefix](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/core/sched/scheduler.py#L3785-L3803) by up to one sliding window. The diagnostic run used scheduler instrumentation. Both links point to the upstream source without that instrumentation. This model uses 128 tokens. The trace classifier expected only the uncached count. The [diagnostic records](../results/1214-profile-controls/diagnostics.json) preserve its eight unclassified labels.

At 192K warm input, the median union of GPU prefill intervals before first text was 20.67 ms. Required work accounts for part of that time. Disabling bounded replay changes how the cache preserves the window and how later layers handle prefill. The separate experiment measured the whole switch. It cannot isolate the cost of those 128 tokens.

We used one four-GPU engine on an eight-B200 host. During profiling the other engine served traffic. The separate replay test restricted traffic. All measured arms used DeepSeek V4.1 Flash 1214, tensor parallelism across four GPUs, vLLM 0.35.0, five draft tokens, CPU Engram offload, FP8 KV cache, prefix caching, 64 sequences, 8,192 tokens per batch and a combined input and output limit of 1,048,576. The host reported driver 580.173.02 and CUDA driver API 13.0. The engine used GPUs 4 to 7, CPUs 8 to 79 and 88 to 159, and the FlashInfer sparse MLA backend. [Recorded model, image and schedule](../results/1214-profile-controls/core/A0/study.json). The [earlier Engram comparison](single-stream-tuning.md) used its own controls.

<a name="the-traces-explain-the-experiment-and-have-no-weight-in-the-score"></a>
### Trace evidence and scoring exclusions

The traces document scheduling behavior and do not contribute to the performance score. The [two uninstrumented controls](../results/1214-profile-controls/controls.json) around the profiling run showed a maximum absolute drift of 3.27% across eight metrics. They account for 666 observations and 300 separate primes. The diagnostic engine used Nsight Systems 2026.5.2.448 with one off request and four traced requests per case. Ten diagnostic primes ran outside the capture intervals. K means 1,000 input tokens. All numbers in the table are milliseconds. The traced columns show medians.

| Input / output | First text off | First text traced | End off | End traced |
|---|---:|---:|---:|---:|
| Cold 8K / 256 | 74.53 | 82.57 | 530.68 | 492.60 |
| Cold 64K / 2,048 | 539.42 | 541.35 | 4,059.29 | 3,835.21 |
| Warm 64K / 512 | 43.94 | 40.25 | 905.45 | 950.85 |
| Warm 192K / 512 | 63.79 | 67.50 | 593.31 | 920.94 |

The first traced 8K request took about 2,464 ms to first text. We kept it in the [ranges](replay-1214/capture-timings.csv). Different prompts and speculative acceptance can affect completion. One off request per case cannot estimate profiler overhead reliably. Every report warned of possible CUDA or NVTX event loss despite the four-rank checks. The portable summary preserves the warnings. Its `coverage_checks_pass` flag checks step joins, matching rank and launch counts and the absence of confirmed event loss. The verifier also checks that the verification steps and accepted drafts, plus the initial token, can account for the output length. The final step can exceed the output limit. These checks cannot establish that every speculative token reached the client or that asynchronous work finished inside the trace. Raw traces and SQL databases stay private.

Each of four traced cold 64K requests used seven prefill chunks of 8,192 tokens and one of 6,656. All 32 chunks matched configured graph sizes, so the grid stayed unchanged. Overlapping kernels and fused collectives make it hard to assign savings to sparse attention or expert matrix multiplication. We deferred Nsight Compute because we lacked a validated reference for an isolated dispatch with the same routing, scales and dependent launches. These observations establish neither hardware saturation nor recoverable time.

<a name="which-requests-count"></a>
## Request eligibility

For each profiling control, 320 fixed-output requests in 120 bursts and ten separate cold retrievals were timed. Three other calls qualified the engine. Each of 150 warm requests had a separate one-token prime. Each supplemental request uses 1,024,000 input tokens and generates 128 output tokens. It checks three planted values on the first line only. The qualification tests covered 1,024,032 and 1,048,448 input tokens with 128 tokens reserved for output, then an independent 8,000-token completion. The 1,048,448-token qualification plus its reservation reaches the combined ceiling exactly. It generated nine tokens. A single request does not establish concurrency at that length.

We matched trial IDs, prompt and token hashes and cached counts. The raw recount checked the first, last and terminal timestamps against private streams. Offline verification checks recorded qualification flags. Tool use, streaming, continuation, vision, thinking modes, cache hits and retrieval require live inference for independent confirmation.

## Disabling bounded replay missed every target

In a separate maintenance window (W9), we ran the original configuration (A0), appended only `--no-swa-bounded-replay` (W1), then restored the original configuration (A1). All three runs used fresh matched inputs without profiling. The router temporarily returned HTTP 503 for authenticated `POST /v1/chat/completions` requests with an `OpenAI/Python` user agent. No unrelated requests reached the measured engine. The profiling controls above use a different seed and play no part in this comparison.

| Ten-burst median | A0 | W1 | A1 | A1 vs A0 |
|---|---:|---:|---:|---:|
| Cold 64K first text, ms | 534.70 | 953.54 | 532.26 | −0.46% |
| Cold 64K decode, tokens/s | 573.45 | 592.99 | 586.49 | +2.28% |
| Cold 64K output, tokens/s | 499.03 | 464.79 | 509.03 | +2.00% |
| Warm 192K first text, ms | 65.95 | 69.77 | 60.45 | −8.34% |
| Cold 64K, 4 streams, tokens/s | 1,156.60 | 924.27 | 1,144.93 | −1.01% |
| Warm 64K, 4 streams, tokens/s | 1,491.45 | 1,545.61 | 1,503.09 | +0.78% |
| Cold 64K, 8 streams, tokens/s | 1,584.90 | 1,184.93 | 1,576.46 | −0.53% |
| Warm 64K, 8 streams, tokens/s | 2,506.35 | 2,415.53 | 2,443.84 | −2.49% |

![Medians and ranges across ten bursts per setting with bounded replay on, off and restored. Cold 64K first text took longer with replay off. Warm 192K control drift reached 8.34%, above the 5% limit, so the comparison was inconclusive.](replay-1214/prefix-replay.svg)

[Full-size bounded replay comparison](replay-1214/prefix-replay.svg)

Warm 192K first text needed to improve by at least 10% against both controls. The other single-stream targets were 15% for cold first text and 10% for decode or output rate. Five metrics crossed a loss limit against at least one control (5% for single-stream results, 10% for concurrent throughput). Warm first text fell 8.34% between controls, beyond the 5% absolute drift limit. That makes the [comparison](../results/1214-prefix-replay/comparison.json) **inconclusive**. The measurements support keeping bounded replay enabled on this engine. They cannot establish a causal regression.

Each run contributed 320 timed core requests, three qualification requests and ten long retrievals. All 30 retrievals passed the first-line check. The 999 observations exclude 450 separate primes. For the cold 1,024,000-token retrievals, median time to first text was [12.168 s before](../results/1214-prefix-replay/long/A0/summary.json), [23.351 s with bounded replay disabled](../results/1214-prefix-replay/long/W1/summary.json) and [12.117 s after restoration](../results/1214-prefix-replay/long/A1/summary.json). Median time to the terminal event was 12.424, 23.614 and 12.358 s respectively. These supplemental timings did not enter the eight-metric decision.

[Recompute the decision](../reproduce/replay_window1214.py) from all three runs. Earlier attempts stopped at the recovery threshold of four waiting requests. One finished the core and eight retrievals before stopping. We excluded every interrupted attempt in full.

<a name="operational-lessons"></a>
### Validation and recovery

- Verify returned tool values even after HTTP success. The keyed tool continuation check failed on each of the first two pre-switch attempts. Both checks passed on the third attempt. After restoration, only the keyed tool continuation check failed on the first attempt. All nine restoration checks passed on retry. Similar failures occurred during an earlier private qualification and after profiling. The cause remains unresolved.
- Require both controls, all ten long retrievals, stable worker identity, measured cache counts and a traffic ledger with no foreign requests. Recovery takes priority over any remaining measurements.
- Preserve the exact exporter revision. Only the registered complete long payloads may use their original producer identity. The verifier rejects altered archived rows.

## Verify the controls and redraw the figure offline

From the repository root, use Python 3.13 with its standard library. These commands need no GPUs, credentials or private files. They verify the pinned inventory, regenerate the schedule, check the recorded prompt and token hashes, recompute metrics and compare both CSV files and both SVGs byte for byte. Expect `controls-stable` for profiling and `inconclusive` for W9.

```sh
set -eu
work=$(mktemp -d)
tool=reproduce
results=results
for study in 1214-profile-controls 1214-prefix-replay
do
  python3 -B "$tool/verify_result_package.py" "$results/$study" > "$work/$study.json"
  python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["outcome"])' "$work/$study.json"
done
python3 -B "$tool/profile_report1214.py" "$results" "$work/report"
diff -ru docs/replay-1214 "$work/report"
```

[Inventory digests](../reproduce/profile_pins1214.py) bind the two packages separately. [Control reconstruction](../reproduce/profile_controls1214.py) checks each arm's image, model, argument hash, seed, schedule and observations. [Trace reconstruction](../reproduce/trace_summary1214.py) starts from sanitized intervals. The offline checks cannot regenerate private streams, re-tokenize prompts from hashes, inspect raw GPU events or prove that service recovered.

## Reproduce the engine change on authorized hardware

Follow the [baseline instructions](launching-1214.md#inspect-the-baseline-launch-without-starting-anything) to obtain the pinned weights and image and qualify a separate test engine. Check the driver, CUDA, topology, free host memory, GPUs, disk space and loopback port before starting. The recorder expects GPUs 4 through 7 on an eight-GPU host. We did not test a standalone four-GPU host. This command only prints a candidate launch. Use exact mount directories for the weights and writable cache.

The example CPU list `0-23` is a placeholder. The measured engine used `8-79,88-159` with GPUs `4,5,6,7`. Set `--cpus` for the CPUs local to your selected GPUs and record the actual affinity.

```sh
python3 -B reproduce/render_replay1214.py \
  --weights /example/weights --cache /example/cache --devices 4,5,6,7 --cpus 0-23
```

Verify the actual CPU affinity, read-only weights and separate writable cache before using any launch command. The live experiment used a private controller on an isolated worker. The portable renderer checks the engine argument digests and appends the flag. Its Docker wrapper has only been checked offline. Follow the [isolated start, readiness check, known answer and stop instructions](launching-1214.md#start-and-check-an-isolated-engine). For W1 substitute `render_replay1214.py` for `launch_1214.py` when rendering the start script.

1. Keep an independent recovery path and the original container. Confirm the absence of other traffic on the test worker. Run A0, W1 and A1 in order with the same seed (190375190 for W9, 115382466 for the separate profiling controls), window ID and full schedule. A1 restores the original container. Use a new cache directory for the candidate. For comparable startup conditions prewarm it with the same configuration on the same hardware. Keep the FlashInfer tuning data separate from prompt state. Record any cache differences. Confirm all ranks, actual model revision and effective arguments, including the startup setting for bounded replay.
2. Use the [capture instructions](launching-1214.md#capture-on-an-authorized-already-isolated-engine) with a fresh observation form and output directories per arm. Set the arm to `A0`, `W1` or `A1`. Require known answers, Fast and Think, streaming, vision, cache, tools and continuation. Before capture, run `python3 -B reproduce/pilot1214.py --seed 1214 --fixture` offline. On the authorized isolated worker only, replace `--fixture` with `--live` for four unscored requests to `/model` on loopback port 31001. Substitute a fresh pilot seed per arm, distinct from the measurement seed. The three core checks allow early stopping within the output budget. The separate 1,024,000-token retrieval requires exactly 128 output tokens. Require all planted codes and check the independent 8,000-token completion after the boundary request. Verify input lengths, worker identity and restart count separately. Test conversational continuation with a separate multi-turn exchange. The portable pilot has only fixture and mocked transport coverage.
3. Capture both the full core and the separate ten long requests. Reconcile all primes, requests, token counts and idle boundaries against the worker before switching. Retain two sealed copies. Stop the experiment and recover on service degradation, a failed check, foreign work or resource pressure. Restore the original route only after the original worker passes its private checks. Verify both workers and public clients.
4. Verify all three long exports against their own core manifest hashes. Compare trial IDs, prompt and token-ID hashes and cache counts across all three arms. Use `python3 -B reproduce/benchmark_1214.py compare` with the three core export directories in A0, W1, A1 order for the core score. The core comparison alone cannot validate the supplement. Any primary target can trigger `eligible-for-review`. To support the warm replay hypothesis, require that verdict, `192000-512-warm-c1/first_ms` in `targets`, all qualification checks and all three verified supplements. Keep new data separate from archived packages and expect timing to vary.
