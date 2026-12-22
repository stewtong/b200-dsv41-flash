<!-- register: launch guide | reader: vLLM operator | consumed: preview one replica and choose an offline or hardware procedure -->
# Run DeepSeek V4.1 Flash 1214 with vLLM on B200 GPUs

Use the [baseline configuration](../configs/1214/baseline.json) for one engine with tensor parallelism across four B200s (TP4), vLLM 0.35.0 and a combined 1,048,576-token limit. Measurements used an eight-GPU host. The [release pins](../configs/1214/releases.json) also identify the earlier deployment.

[Preview](#inspect-the-baseline-launch-without-starting-anything) · [Start one engine](#start-and-check-an-isolated-engine) · [Verify published data](#recompute-the-deployment-and-engram-comparisons-offline) · [Replay Chat logs](#replay-a-recorded-chat-completions-comparison-without-gpus) · [Try synthetic requests](#run-a-three-arm-rehearsal) · [Live capture](#capture-on-an-authorized-already-isolated-engine) · [Interpret results](#interpret-the-numbers) · [All tools](../reproduce/README.md)

## Inspect the baseline launch without starting anything

From the repository root with Python 3.12 or later, print the Docker command and capture template. The example directories can be empty or absent. Neither command starts a container, downloads weights or needs a GPU. The preview, two-package replay, Chat tests and synthetic rehearsal below work with Python 3.12. Use Python 3.13 for the [full archive walkthrough](1214/README.md#verify-the-report-offline).

```sh
python3 -B reproduce/launch_1214.py --weights /example/weights --cache /example/cache \
  --devices 4,5,6,7 --cpus 8-79
python3 -B reproduce/benchmark_1214.py template
```

**This command describes one replica.** The [renderer](../reproduce/launch_1214.py) fixes the host port at 31001 on loopback. Running the same command twice would reuse that port. To build the [two-replica layout](../README.md#deployment-decisions), provide two endpoints with distinct host ports, separate GPU sets and writable caches, and CPU affinity appropriate to each set. The renderer has no host-port override. You must change the host port in the second Docker command yourself and configure the router separately. The [placement experiment](placement-1214.md#run-on-two-replicas) addresses each endpoint directly.

The launch examples use `--cpus 8-79` as a placeholder. Choose a CPU list that matches the GPU topology on your host. The [Nsight Systems experiment](profile-1214.md) used `--cpus 8-79,88-159` with GPUs `4,5,6,7`.

The single-engine recording procedure targets GPU indices 4 through 7 on an eight-GPU host. The renderer can display different mappings. The recorder enforces the study layout. No standalone four-GPU performance result is implied.

Add `--resident` to preview the GPU Engram experiment (E1). For the original CPU-offload run (A0) and its repeat after restoration (A1), record the exact 44 baseline arguments starting at `serve`. For E1, change only the value following `--engram-config` to `{"cpu_offload":false}`. The recorder and replay check the SHA-256 of the canonical argument list for each arm. An unrelated change, even with a fresh checksum, fails validation. These examples describe a new local installation and were not run as a deployment during package review.

### Start and check an isolated engine

Download [the checkpoint](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/tree/1589ebaad349c28fa53ee02584ff0b48c1728522) under its access terms. Verify the pinned image digest and checkpoint files. Select four available B200s, their host CPUs, an idle loopback port 31001 and separate local directories for weights and the writable cache. Check host RAM, disk, GPU memory, driver, CUDA and container support.

Use Linux, NVIDIA Container Toolkit, Docker, Python 3.12 or later, curl and a compatible driver. The measured 1214 engine reported driver 580.173.02 and CUDA 13.0. The baseline sets `--gpu-memory-utilization 0.90` and offloads Engram to host memory. The study did not establish minimum host RAM, disk space, driver or toolkit versions. Follow the checkpoint's license and access terms. No weights are included. Set `WEIGHTS` to the verified checkpoint directory and `CACHE` to a separate writable directory. Confirm the CPU list, free devices and idle loopback port before running the example. Review the generated Docker command before executing it. Keep the returned container ID for cleanup.

```sh
set -eu
work=$(mktemp -d)
python3 -B reproduce/launch_1214.py --weights "$WEIGHTS" --cache "$CACHE" \
  --devices 4,5,6,7 --cpus 8-79 > "$work/start.sh"
cat "$work/start.sh"
```

Run the reviewed file in the same shell. If readiness fails, inspect the recorded container's logs for model access, memory and device errors. Stop that container before retrying.

```sh
cid=$(sh "$work/start.sh")
printf '%s\n' "$cid" > "$work/container"
url=http://127.0.0.1:31001
curl -fsS --retry 360 --retry-delay 10 --retry-connrefused --max-time 5 "$url/health"
curl -fsS -H 'Content-Type: application/json' "$url/v1/chat/completions" \
  -d '{"model":"/model","messages":[{"role":"user","content":"Return only the number 37."}],"temperature":0,"max_tokens":32,"chat_template_kwargs":{"thinking":false}}' \
  | python3 -c 'import json,sys; sys.exit(json.load(sys.stdin)["choices"][0]["message"]["content"].strip() != "37")'
```

After testing, preview the exact container and stop it only after matching the image and port to this launch. Preserve the checkpoint and cache.

```sh
docker inspect --format '{{.Id}} {{.Config.Image}} {{json .HostConfig.PortBindings}}' "$cid"
```

After that check, stop the identified container.

```sh
docker stop "$cid"
```

## Recompute the deployment and Engram comparisons offline

Use Python 3.12 or later at repository root. The replay uses the standard library and needs no GPU, credentials or private files. Use a new output directory. The two package names select different studies.

```sh
set -e
work=$(mktemp -d)
tool=reproduce
results=results
for study in 1214-paired-k5 1214-single-stream
do
  python3 -B "$tool/release1214.py" "$results/$study" --output "$work/$study"
  for item in "$work/$study"/*
  do
    cmp "$item" "$results/$study/$(basename "$item")"
  done
done
```

The [deployment comparison](paired-k5-1214.md) checks 120 groups and 27,933 completions in 27,934 scheduled requests. Input pins bind the complete measurement tables. The verifier recounts timings, exclusions, mixed deadlines and window passes. Channel counts and engine diagnostics remain recorded observations. The [Engram comparison](single-stream-tuning.md) checks 969 core observations and 30 separate long retrievals. Of the 999 observations, 990 were timed. The 450 one-token warm primes are separate. Check the three long exports against the reviewed manifest digests and the matching core. The verdict must be `inconclusive`. Fixture results below do not carry this evidence.

The published `results/1214-single-stream/` contains `core/` and `long/` from the token-ID benchmark. Use these commands to verify that package and the paired deployment comparison in place.

```sh
for study in 1214-paired-k5 1214-single-stream
do
  python3 -B reproduce/verify_result_package.py "results/$study"
done
```

## Replay a recorded Chat Completions comparison without GPUs

Use this path only for a separate Chat export. The Chat client records streamed visible text timing. The published single-stream study sent token IDs to `/v1/completions` with a different prompt generator and scoring method. Keep the timings separate.

With Python 3.12 or later, run the tests from the repository root to try the replay without a dataset. They create temporary synthetic observations, exercise both controls and check that corrupt records fail.

```sh
python3 -B -m unittest discover -s tests -p 'test_chat_replay1214.py'
```

For a separate Chat export, set `PACKAGE` to a directory named `1214-single-stream` outside `results/`. Include `chat.json`, `analysis.json` and `SHA256SUMS`. Under `results/`, the [verifier](../reproduce/verify_result_package.py) expects the published package format even if the Chat export has the same directory name. It checks file coverage and recalculates the report from the recorded observations. These commands only read local data.

```sh
set -eu
python3 -B reproduce/verify_result_package.py "$PACKAGE"
python3 -B reproduce/chat_replay1214.py reproduce "$PACKAGE" | cmp - "$PACKAGE/analysis.json"
python3 -B -c 'import json,sys; print(json.dumps(json.load(open(sys.argv[1]))["comparisons"], indent=2))' "$PACKAGE/analysis.json"
```

To build a package from your own compatible logs, set `SWEEP_COPY` to a frozen directory with the dispatch, trial and event ledgers and per-arm settings. The [offline test](../tests/test_chat_replay1214.py) shows the input fields and [replay code](../reproduce/chat_replay1214.py) defines the exact order. Use a new destination outside the repository. The exporter removes host timestamps, raw text and operator metadata. Review output before sharing.

```sh
work=$(mktemp -d)
PACKAGE="$work/1214-single-stream"
python3 -B reproduce/chat_replay1214.py export "$SWEEP_COPY" "$PACKAGE" --source snapshot
```

The Chat workload used greedy decoding with thinking disabled, fixed output lengths and a two-token warm prime. Early stopping and agent task quality require separate measurements. A0 is the opening control and A1 is the closing control. Screens use five matched repeats. Full comparisons use ten, including concurrency four and eight. A snapshot can lack A1. A screen alone cannot establish a winner.

In `analysis.json`, positive changes mean faster performance. `paired_pct` takes the median of per-pair percentage improvements. `clean_pct` omits pairs where either side flagged repeated text. One flagged lane excludes the whole paired burst. Check `clean_pairs` alongside `pairs`. A null estimate means no pairs remain. `excluded_repeats` lists zero-based indices. Filtering can change which prompts contribute, so use it only to assess sensitivity.

`cells` reports request medians and aggregate burst throughput. `cell_sensitivity` pairs the median request in each burst for each metric and pairs whole bursts for aggregate throughput. Times use seconds except `first_ms`. Rates use output tokens per second. The replay checks recorded first-text latency and decode rates for consistency. The original stream timestamps and token-ID hashes are unavailable.

## Run a three-arm rehearsal

Use Python 3.12 or later from the repository root. The harness needs only the standard library. Each invocation uses a new destination. A0 and A1 represent the original configuration before and after the candidate E1. The fixture exercises the same scheduling, stream parsing, persistence and scoring code as capture.

```sh
set -eu
work=$(mktemp -d)
cli=reproduce/benchmark_1214.py
python3 -B tests/test_stream1214.py
for arm in A0 E1 A1
do
  python3 -B "$cli" fixture "$work/private-$arm" --arm "$arm"
  python3 -B "$cli" export "$work/private-$arm" "$work/$arm"
  python3 -B "$cli" verify "$work/$arm"
done
python3 -B "$cli" reproduce "$work/A0"
python3 -B "$cli" bundle "$work/1214-single-stream" "$work/A0" "$work/E1" "$work/A1"
python3 -B reproduce/verify_result_package.py "$work/1214-single-stream"
```

Expect 323 observations per arm. The final result must say `fixture-only`. The three checks include two long-context retrievals and an independent 8K request. Twelve timed workloads contribute 120 bursts and 320 requests. Single-stream inputs cover 8K through 512K. The 64K checks include concurrent bursts of four and eight. Use `--mode screen` for 28 observations with five repetitions per short workload. A screen cannot produce a final comparison.

Each export contains a schema and run identity, a sanitized timing table, summary statistics, a throughput chart and checksums. `verify` regenerates the package, including the chart, from the recorded trial rows. `compare A0 E1 A1` prints paired changes instead of writing a bundle. Retain private manifests separately to establish provenance. Checksums detect changes after sealing. They do not authenticate an operator or reproduce an answer's content.

For Nsight Systems diagnostics and the separate experiment with bounded replay disabled, [verify the profiling controls](profile-1214.md#verify-the-controls-and-redraw-the-figure-offline).

## Capture on an authorized, already isolated engine

Keep private run data outside the checkout. Fill a copy of `template` from observed facts for each arm. Supply the worker and window identities, exact served model, resolved arguments, tokenizer and template, host and runtime observations, KV allocation, feature checks and receipt hashes. Use identical seed and window values across paired arms. Never include secrets or request headers. Verify the GPU mapping, rank readiness, a known answer, tools, vision and interactive behavior separately before timing. Do not use synthetic qualifications for live runs.

The live path makes unauthenticated loopback calls only. It tokenizes deterministic synthetic English text via `/tokenize`, then streams token-ID prompts via `/v1/completions`. It requires cached-token details in the final usage event, a finish reason and a terminal marker. Warm cells prime the prefix first. The fixed-output panel uses greedy sampling and ignores early EOS. It cannot measure natural stopping, chat-template behavior or agent quality. A real hardware trial remains necessary to confirm transport compatibility, timings and 1M retrieval.

```sh
python3 -B reproduce/benchmark_1214.py capture "$PRIVATE_RUN" \
  --observations "$OBSERVATIONS" --model "$SERVED_MODEL" --live
python3 -B reproduce/benchmark_1214.py export "$PRIVATE_RUN" "$EXPORT"
python3 -B reproduce/benchmark_1214.py verify "$EXPORT"
```

Set the four variables to the new private directory, completed form, model ID and new export directory. Only the capture command sends inference requests. Run the same sequence per arm and use the live comparison commands below. A missing live check or control drift above 5% prevents a recommendation. Cold prefix reuse, incomplete output, missing usage and changed prompts invalidate comparisons. Preserve the failed run. Repeating the same capture command resumes completed blocks, but an unresolved in-flight attempt requires reconciliation and fresh matched inputs. Stop only the owned test engine when done.

### Capture the ten timed long retrievals separately

For each new full measurement use fresh sibling directories `LONG_RAW` and `LONG_EXPORT` outside the checkout. Keep all output paths disjoint from the sealed inputs. Set `tool=reproduce`. The following commands contact the isolated engine during capture only.

```sh
set -eu
tool=reproduce
python3 -B "$tool/million1214.py" capture "$PRIVATE_RUN" "$LONG_RAW" --live
```

Successful [core](../reproduce/record1214.py) and [long](../reproduce/million1214.py) captures each write `manifest.json` automatically. Before exporting the long run, protect both raw directories against further writes and copy them to protected storage. Set `MIRROR` to the protected parent containing independent copies named `core` and `long`. Keep this copy separate from the working tree. Compare both manifests and use the protected core digest for verification.

```sh
set -eu
digest=$(python3 - "$PRIVATE_RUN" "$LONG_RAW" "$MIRROR" <<'PY'
import hashlib
from pathlib import Path
import sys

core, long_run, mirror = map(Path, sys.argv[1:])
for name, raw in (("core", core), ("long", long_run)):
    source = raw / "manifest.json"
    protected = mirror / name / "manifest.json"
    if source.samefile(protected) or protected.is_symlink():
        raise SystemExit(f"{name} needs an independent manifest")
    data = protected.read_bytes()
    if data != source.read_bytes():
        raise SystemExit(f"{name} manifest mismatch")
    if name == "core":
        digest = hashlib.sha256(data).hexdigest()
print(digest)
PY
)
python3 -B "$tool/million1214.py" export "$PRIVATE_RUN" "$LONG_RAW" "$LONG_EXPORT"

python3 -B "$tool/million1214.py" verify "$EXPORT" "$LONG_EXPORT" --manifest-sha "$digest"
python3 -B "$tool/million1214.py" reproduce "$EXPORT" "$LONG_EXPORT" --manifest-sha "$digest" | cmp - "$LONG_EXPORT/summary.json"
```

For a new run set `START`, `RESIDENT` and `RETURN` to the three core exports in order and `BUNDLE` to a fresh directory. Verify the supplemental exports separately as above. Open `rows.json` in each long export. Compare the ten entries in `rows` in order. Stop if any `trial`, `ids_sha`, `prompt_sha` or `cached` value differs across the three exports. The [published study verifier](../reproduce/release1214.py) performs this comparison for the archived data. The core bundle commands below skip the long exports.

```sh
python3 -B reproduce/benchmark_1214.py bundle "$BUNDLE" "$START" "$RESIDENT" "$RETURN"
python3 -B reproduce/benchmark_1214.py check-bundle "$BUNDLE"
```

The release verifier pins the published inputs. It does not accept new measurements. The revised recording tools reject overlapping paths and generate new source hashes. The frozen study retains the original recorder and generator hashes. Its supplemental verifier accepts the earlier generator only for the three exact released payloads.

## Interpret the numbers

First text measures dispatch to the first nonempty text chunk. Decode speed estimates tokens per second from the first to last text chunk, using output count minus one. Output throughput includes prompt processing and divides all output tokens in a burst by the interval from earliest dispatch to last completion. The chart shows median and range across bursts. Concurrent rates are aggregate.

The comparison checks the same improvement against both controls. Targets are 10% better 64K decode or overall output rate, 10% lower warm 192K first-text time, or 15% lower cold 64K first-text time. Other primary metrics may lose at most 5%, concurrent throughput at most 10%. A qualifying result is a candidate for review. Preserve failures and check raw events independently before publishing.
