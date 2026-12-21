# Measure cold starts through a streaming chat endpoint

Run the client against an OpenAI-compatible Chat Completions server. It uses the Python standard library. Supply the server root and the model name served by that endpoint. For authenticated servers, set `OPENAI_API_KEY` through your existing credential manager. Use a trusted endpoint with TLS or a local connection.

```sh
python3 -B reproduce/cold_burst.py --base "$SERVER_ROOT" --model "$MODEL" --out bursts.csv
python3 -B reproduce/startup1214.py --csv bursts.csv --svg bursts.svg
```

The server needs a chat-aware `/tokenize` endpoint returning `count`, the `thinking=false` chat template option, `ignore_eos` and streaming usage. These are server extensions. On a vLLM or SGLang deployment with different tokenization or thinking controls, adapt `count_tokens` and `prepare` to that server's template. Check rendered lengths against response usage. Only the vLLM path was used for this study.

## Workload

The client sends eight unscored warmup requests with 32 output tokens, then six blocks alternating between widths 1 and 8 and widths 8 and 1. Scored requests ask for 65,536 input and 1,024 output tokens. Each uses greedy decoding and a new session ID. The client draws padding from a fixed vocabulary using the seed plus ten times the burst index plus the zero-based position. Warmup is index zero. Change `--seed` for a fresh run against a warm cache. Distinct session IDs alone cannot prevent prefix reuse.

The client counts tokens before dispatch, opens a connection per request and waits at a barrier before sending. Each burst has its own monotonic time origin. The CSV records seconds, completed token counts, reported cache hits, finish reasons, errors and synthetic prompt hashes. It omits prompts and generated text. A blank cache field means unknown. Only zero reported hits support a cold label. Exclude `warm` from comparisons. The timeline command shows every row including warmup, and requires a visible start for every stream.

## Interpreting starts

`first` is the first nonempty content delta. Role and reasoning events do not count. `end` marks the stream terminal or failure. Report errors alongside successful timings. The optional `replica` column can be added by a trusted server-side observer using the per-request session IDs passed into `burst`. For a custom collector, call `run(args, measure=...)` with a wrapper around `burst` to map burst and position to those IDs locally. Export only anonymous replica numbers. The standalone CSV omits session IDs.
