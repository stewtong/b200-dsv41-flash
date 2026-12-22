<!-- register: experiment guide | reader: inference researchers | consumed: reproduce a paired screen -->
# Compare fixed and adaptive verification under concurrency

[Read the 1214 results](adaptive-verification-1214.md) · [Choose another client](../reproduce/README.md)

The [baseline](../configs/1214/baseline.json) uses five DSpark draft tokens. The candidate changes only `enable_adaptive_verification` to `true` in `--speculative-config`. Keep the same weights, four GPUs, engine flags and request mix. Test a single isolated engine directly. The client does not switch the engine.

## Run the same prompt sets on each engine start

Use Python 3.10 or newer from the repository root. Set `SERVER_ROOT`, `MODEL` and a new private log directory `LOG_DIR`. Set `ARM` to `A0` for fixed K5, `B` for adaptive K5 and `A1` for restored fixed K5. Run the command once after each engine start. The client sends its credential to the tokenization, chat and metrics endpoints. The example clears inherited authentication. Use HTTPS and a scoped credential for remote access.

```sh
env -u OPENAI_API_KEY python3 -B reproduce/adaptive_burst.py \
  --base "$SERVER_ROOT" --model "$MODEL" --arm "$ARM" \
  --config configs/1214/adaptive-burst.json --out "$LOG_DIR/$ARM.jsonl"
```

The [driver](../reproduce/adaptive_burst.py) warms each arm with 16 requests. It then replays five shuffled sets of 1, 4, 8, 16 and 32 concurrent requests. Each prompt has 64,000 input tokens and a fresh salt. Use greedy decoding with thinking off, ignore EOS and request 2,048 output tokens. Check the returned input lengths and cache hits. The server must honor per-request cache salts.

The [rerun scorer](../reproduce/adaptive_rerun.py) checks warm-up success, burst order, request positions and prompt seeds before comparing the three logs. Run it once after restoring fixed K5 and recording A1. The original scoring functions assume the inputs already match.

```sh
python3 -B reproduce/adaptive_rerun.py "$LOG_DIR/A0.jsonl" "$LOG_DIR/B.jsonl" "$LOG_DIR/A1.jsonl"
```

## Interpret the 16-request comparison

Output throughput equals successful output tokens divided by time from the first dispatch to the last terminal event, capped at 180 seconds. Count only successes by that cutoff. The socket timeout limits individual blocking operations. Each request's wait includes connection setup and ends at the first nonempty content event. Compare median wait and nearest-rank p95 completion. At concurrency 16 the p95 is the slowest request.

Pair by set. Calculate the percentage change separately against each fixed control. If the median change between controls exceeds 5% in absolute value on any decision metric, the comparison is inconclusive. A follow-up requires complete, cold, error-free bursts at concurrency 16. Against each control require at least 5% median throughput gain, strict wins in at least four of five sets and no more than a 5% median increase in either latency metric. Other widths are exploratory.

Scrape Prometheus counters around each burst. The draft counter counts drafts across requests. Multiple requests can draft in one engine iteration. The running-request gauge includes prefill, so it cannot establish the exact number of sequences in each GPU decode step. Interpret skipped proposals and verified counts only when the corresponding counters are available. Each arm shares one engine start across five sets.
