# A 5/3 split increased throughput but delayed the last stream’s first visible text

Moving one of eight cold requests from an even 4/4 split to 5/3 increased whole-burst output throughput by **7.2%** and added **535 ms (18.9%)** to the wait for the last stream’s first visible text. These are median paired changes across six blocks on DeepSeek V4.1 Flash 1214 with two four-GPU B200 replicas under varying background load.

We timed each burst from the earliest dispatch until the last of the eight streams delivered its first nonempty content. For throughput we counted all output tokens and timed the burst through the last completion. At 7/1, throughput fell and the wait grew relative to 4/4.

| Requests per replica | Median time to first visible text on all eight streams | Median paired change in wait vs 4/4 | Longer wait than 4/4 | Median paired change in output tokens/s vs 4/4 |
|---|---:|---:|---:|---:|
| 4/4 | 2.876 s | Reference | Reference | Reference |
| 5/3 | 3.375 s | +535 ms (+18.9%) | 5 of 6 | +7.2% |
| 7/1 | 4.661 s | +1,574 ms (+55.7%) | 6 of 6 | −10.5% |

The 5/3 split increased throughput in four of six blocks and lengthened the wait in five. The replica assigned more prompts delivered the last stream's first visible text in all 12 uneven bursts. We computed each change within a block before taking the median, so subtracting the column medians gives a different number.

![With a 5/3 split, the last stream showed its first text later than with 4/4 in five blocks and 174 ms earlier in block 6.](placement-1214.svg)

[Full-size placement timelines](placement-1214.svg)

The figure lists replica 0 first and replica 1 second. Each dot marks first visible text for one request. In block 1, the 4/4 split produced four pairs. Replica 0 handled the last two starts at 5/3 and the last six at 7/1.

## Five requests on one replica often reproduced the original pattern

We grouped consecutive starts less than 250 ms apart, a cutoff chosen before the run between the [earlier study's](startup-1214.md) within-pair and between-group gaps. The original **2-2-2-1-1** pattern returned in five of six 5/3 bursts. At 150 ms it returned in three, and at 350 ms in five. The measured wait times above use no grouping threshold.

At 250 ms, four of six balanced bursts formed four pairs. All six 7/1 bursts formed one pair followed by six single starts. Block 6 shows the limit of counting requests alone. With four requests on each replica, replica 1 started two streams before replica 0 started its first. The final stream started 174 ms earlier with 5/3 than with 4/4 in that block.

## What the placement test isolates

On December 21, 2026 UTC, all 144 scored requests completed with 65,536 input tokens, 1,024 output tokens, thinking off and zero reported cache hits. All assignments matched the observer. Dispatch spread stayed below 5 ms. Eight warmup requests were excluded.

Other traffic [overlapped every burst](../results/1214-placement/overlap.csv). Replica 1 had more running requests in every pre-burst snapshot. We assigned the larger share to each replica in three blocks. The test measures the effect of assigning these prompts under changing load. It cannot establish a universal routing policy, isolate a GPU kernel or measure the router's decision time.

## How to repeat the comparison

The [driver](../reproduce/placement1214.py) sends a single eight-request burst through two separately addressable Chat Completions endpoints. We used the private observers in front of the same two four-GPU vLLM 0.35.0 replicas as the [routed study](startup-1214.md). This bypasses the placement decision in the router. Both replicas kept the [1214 configuration](../configs/1214/baseline.json), including DSpark with five draft tokens, FP8 KV cache and chunked prefill with an 8,192-token batch budget.

Each block reuses eight distinct synthetic prompts across all three splits. We shuffled the eight positions once per block. Moving one or three requests from the balanced allocation created 5/3 and 7/1. The replica receiving the extra work alternated by block. We used all six orders of the three splits, shuffled with seed `20261221`. Each split appeared twice in each position. Every request used a fresh session ID and cache salt. The prefix cache stayed on.

One barrier released all eight requests. The client recorded dispatch immediately before each HTTP request, so elapsed time includes connection setup. Dispatch spread measures the gap between the first and last client calls. A server-side observer joined each synthetic session ID to its destination and verified usage. The public [request rows](../results/1214-placement/requests.csv) contain assignment, observed replica, relative client times in seconds and hashes of prompts and salts. The observer measures its own interval to first visible text after the request body arrives. All startup comparisons use the client clock.

For each stream, we timestamp the first nonempty content delta. The last of those timestamps minus the earliest dispatch gives the wait for all eight streams. Output throughput is 8,192 output tokens divided by seconds from earliest dispatch through the final stream terminal. Within each block, subtract the 4/4 value from the value for the uneven split. For percentage changes, divide that difference by the 4/4 value and multiply by 100.

### Replay the recorded run without GPUs

Run from the repository root with Python 3.13.

```sh
python3 -B reproduce/verify_result_package.py results/1214-placement
python3 -B reproduce/placement_report.py --svg placement.svg
cmp docs/placement-1214.svg placement.svg
```

The verifier checks all recorded assignments, matched prompts, distinct salts, cache hits, token counts, stream completion and the regenerated [burst table](../results/1214-placement/bursts.csv). It also verifies the [warmup](../results/1214-placement/warmup.csv) separately. The figure groups bursts by split within each block. The table preserves execution order. Its `order` field lists the replica indices in order of first visible text, and `size` is the larger request count.

### Run on two replicas

Use two trusted endpoints serving the same model. The first needs a chat-aware `/tokenize` endpoint. Both need the [client extensions](cold-burst.md), cache salts and reported cached token counts. We tested the driver on vLLM. The example clears the inherited API key because the client would otherwise send it to both replicas. See [authentication](cold-burst.md) before using a protected endpoint.

```sh
env -u OPENAI_API_KEY python3 -B reproduce/placement1214.py --replicas "$REPLICA_0" "$REPLICA_1" \
  --model "$MODEL" --out placement.csv &&
python3 -B reproduce/startup1214.py --csv placement.csv
```

This command prints starts and gaps for a new run, including warmup. The paired report above uses the published run with verified assignments. The standalone client records only the requested target. To verify placement independently, pass a wrapper around `send_group` to `run(args, measure=...)` and join the session IDs to local per-replica observations. Keep those identifiers private. A load-balanced URL cannot establish which replica served a request.
