<!-- register: client guide | reader: serving engineer | consumed: measure stream starts -->
# Measure cold starts through a streaming chat endpoint

[See the routed bursts](startup-1214.md) · [Compare direct placements](placement-1214.md) · [Choose another client](../reproduce/README.md)

Run the Python standard-library client against a trusted Chat Completions server. Supply the server root and the model name served by that endpoint.

**Authentication.** Both benchmark clients send any inherited `OPENAI_API_KEY` to the configured servers, including the token counting endpoint. The examples clear it for unauthenticated runs. For authentication, use an isolated environment with a dedicated benchmark credential scoped to the intended servers. Set it through your credential manager and omit `env -u OPENAI_API_KEY` only in that environment. Use HTTPS for remote endpoints.

```sh
env -u OPENAI_API_KEY python3 -B reproduce/cold_burst.py --base "$SERVER_ROOT" --model "$MODEL" --out bursts.csv &&
python3 -B reproduce/startup1214.py --csv bursts.csv --svg bursts.svg
```

The server needs a chat-aware `/tokenize` endpoint returning `count`, the `thinking=false` chat template option, `ignore_eos` and streaming usage. These are server extensions. On a vLLM or SGLang deployment with different tokenization or thinking controls, adapt `count_tokens` and `prepare` to that server's template. Check rendered lengths against response usage. Only the vLLM path was used for this study.

## Workload

The client sends eight unscored warmup requests with 32 output tokens, then six blocks alternating between widths 1 and 8 and widths 8 and 1. Scored requests ask for 65,536 input and 1,024 output tokens. Each uses greedy decoding and a new session ID. The client draws padding from a fixed vocabulary using the seed plus ten times the burst index plus the zero-based position. Warmup is index zero. Change `--seed` for a fresh run against a warm cache. Distinct session IDs alone cannot prevent prefix reuse.

The client counts tokens before dispatch and waits at a barrier. It records dispatch immediately before each HTTP call. Elapsed times include connection setup and any TLS handshake. Each burst has its own monotonic time origin. The CSV records seconds, completed token counts, reported cache hits, finish reasons, errors and synthetic prompt hashes. It omits prompts and generated text. A blank cache field means unknown. Only zero reported hits support a cold label. Exclude `warm` from comparisons. The timeline command includes warmup and requires first visible text for every stream. If capture fails, inspect the error column before scoring any rows.

## Interpreting starts

`first` is the first nonempty content delta. Role and reasoning events do not count. `end` marks the stream terminal or failure. Report errors alongside successful timings. The optional `replica` column can be added by a trusted server-side observer using the per-request session IDs passed into `burst`. For a custom collector, call `run(args, measure=...)` with a wrapper around `burst` to map burst and position to those IDs locally. Export only anonymous replica numbers. The standalone CSV omits session IDs.
