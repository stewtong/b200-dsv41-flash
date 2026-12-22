<!-- register: reproduction guide | reader: inference developers | consumed: run and score a comparison -->
# Measure interactive delay while batch work runs

[Read the 1214 results](mixed-load-1214.md) · [Choose another client](../reproduce/README.md)

Use Python 3.10 or newer from the repository root with a trusted Chat Completions server. Set `SERVER_ROOT`, `MODEL` and `NEW_DIRECTORY` (a path that does not yet exist). Choose a different positive integer `RUN_ID` for each attempt on a warm server. The client sends any inherited `OPENAI_API_KEY` to both the tokenization and chat endpoints. The example clears it. For remote authentication use HTTPS and a credential scoped to that server.

```sh
env -u OPENAI_API_KEY python3 -B reproduce/mixed_rerun.py capture \
  --base "$SERVER_ROOT" --model "$MODEL" \
  --run-id "$RUN_ID" "$NEW_DIRECTORY"
python3 -B reproduce/mixed_rerun.py score "$NEW_DIRECTORY"
```

The [rerun tool](../reproduce/mixed_rerun.py) calls the original client and records the journal checksum after all 40 windows drain. It writes `blocks.csv` only for a complete, unchanged journal with the expected output lengths and cache counts. Keep the journal private. It contains session identifiers and wall times. Report interruptions, short responses and cache misses separately. Never splice windows across attempts. The original [scoring functions](../reproduce/mixed_score.py) assume complete input.

## What changes between windows

Each of eight blocks randomizes five windows. One and four users each run with and without 36 outstanding batch jobs. The fifth condition is batch alone. Batch workers replace completed requests until cutoff. Each window has a 15-second lead-in and 90 scored seconds. All requests finish or fail before the next window. The schedule takes 70 minutes plus tokenization, priming and drain time.

Interactive groups arrive at 10, 30, 50 and 70 seconds. Each combination of length and reuse occupies each offset twice across eight blocks. Interactive requests use 8,192 or 65,536 input tokens and generate 512 tokens. Before the lead-in, a one-output-token request primes each shared prefix. The paired turn uses the same session and salt but changes the suffix after 7,168 or 57,344 tokens. Batch jobs use 8,192 input tokens, 1,024 output tokens and fresh salts.

The client sends `cache_salt` on every chat request. The vLLM 0.35.0 benchmark also uses token IDs from chat-aware `/tokenize`, a one-token padding vocabulary, `thinking=false`, `ignore_eos`, session affinity and streaming usage. For SGLang or other deployments, adapt tokenization, template handling, prefix isolation, output-length controls and cache accounting to the server. Check rendered IDs and observed reuse before interpreting the priming effect. SGLang is untested.

**Cache isolation.** Check `usage.prompt_tokens_details.cached_tokens` on the path you benchmark. In the [streaming chat comparison](mixed-load-1214.md#how-router-versions-handle-cache-salts), changing only `cache_salt` left 8,064 of 8,192 tokens cached through vLLM Router v0.1.14. Router v0.1.18.1 and direct vLLM both reported zero.

To reproduce the B200 run, rotate the first padding word between windows. Keep the routing key and remaining words fixed for matched requests within a block. Each prime shares that first word with its paired turn. Consecutive run IDs move the prompt seed by 10 million, keeping the eight blocks’ seed ranges disjoint. Incrementing the original seed by one would repeat the next job’s prompt.

## How the scorer pairs requests

Times use a monotonic clock. Wait starts immediately before HTTP dispatch and ends at the first nonempty content delta. It includes connection setup and excludes role and reasoning events. Within four-user groups use the median individual wait and report the last arrival of visible text from earliest dispatch separately. Subtract the interactive-only wait from the mixed wait to get D in milliseconds. A missing visible response leaves that pair incomplete.

- H1 compares cold D at 65,536 versus 8,192 tokens.
- H2 subtracts primed D from fresh D at each length. The primary contrast uses one user and 65,536 tokens.
- H3 averages the four percentage wait increases equally, then subtracts percentage batch throughput loss. Count successful batch output tokens for completions in [0, 90) seconds and divide by 90. Positive values mean delay rose proportionally more than throughput fell.

The scorer also bounds the effect of jobs crossing either boundary by assigning zero or all their successful output to the interval. These bounds describe sensitivity to accounting. They cannot recover exact token generation times. Report failures, short outputs, usable pairs and the eight block estimates alongside medians.
