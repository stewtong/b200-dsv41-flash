<!-- register: historical benchmark index | reader: inference engineer | consumed: compare experiments and check measurements -->
<a name="deepseek-v41-flash-1017-on-eight-nvidia-b200-gpus"></a>
# DeepSeek V4.1 Flash 1017 benchmarks on eight NVIDIA B200 GPUs

Four deployment layouts were benchmarked on [DeepSeek V4.1 Flash 1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017). Performance varied with request concurrency and prefix cache reuse. The [1214 deployment](../1214/README.md) retained two four-GPU replicas using four-way tensor parallelism (`2xtp4`).

- [Layout comparison](#layouts-in-cold-and-warm-bursts). With speculation disabled, `2xtp4` led for one cold request from 8K through 512K input tokens. Other layouts led at higher concurrency.
- [Per-replica latency targets](#two-tp4-replicas-met-the-latency-target-with-thinking-on). Each replica had to meet the 30-second completion p95 target separately. Pooling requests could hide a slow replica.
- [K5 draft-token acceptance](#k5-advanced-about-three-tokens-per-draft-step-on-real-text). The number of tokens advanced per draft step depended on the prompt and replay method.

The [paired release comparison](../paired-k5-1214.md) kept static DSpark speculation with five draft tokens (K5) on both releases. The comparison with speculation disabled (NoSpec), layout rankings and load limits here apply only to 1017.

[Six studies and checksums](#studies) · [Inspect the four layouts](../frozen-configurations.md) · [Back to the repository](../../README.md)

## Findings for 1017

### Two TP4 replicas met the latency target with thinking on

In the [capacity study](../../results/capacity-at-latency-target/report.md#capacity-of-2xtp4-k5), both K5 replicas passed every run through 0.544 W1 or 0.267 W2 conversations/s per node. W1 has eight turns with prompts of 49K to 116K tokens per turn. W2 has four turns of 243K to 445K tokens. K means 1,000 tokens.

The node rate adds the two replica rates. For example, [each replica received 98 conversations in 360 seconds](../../results/capacity-at-latency-target/tables/arms.csv) on the same W1 schedule. That gives 0.272 conversations/s per replica and 0.544 per node.

Each replica had to meet a completion p95 of 30 s and a first-output p95 of 10 s and finish all work within the 120-second drain. First output measures dispatch to the first nonempty streamed chunk. Completion p95 includes every scheduled measured turn, counting unfinished turns as infinitely late. The node p95 pools both replicas, so a node value below 30 s can still mask a failing replica.

**The highest loads where every run passed (0.544 W1 and 0.267 W2 conversations/s per node) each rest on one arrival draw.** A draw is one Poisson arrival schedule. Measured arrivals count conversations scheduled to start in the 360-second measurement period, divided by 360. The generator's rate settings differed from measured arrivals by up to 18%.

- At 0.539 W1 conversations/s per node, all four two-replica runs across two draws passed. One of those draws also ran three times on one K5 replica beside NoSpec. Counting all K5 replica runs of that draw, 8 of 9 passed.
- Across three W1 draws at 0.572 to 0.578 conversations/s per node, both replicas passed on only one draw. At 0.578, node completion p95 was 27.8 s on the passing draw and 30.5 s on the failing draw. Replicas receiving identical streams differed by at most 1.9 s across all W1 runs.
- At 0.300 W2 conversations/s per node, three draws spanned 29.9 to 40.5 s. The largest difference between replicas there was 5.6 s.

### NoSpec missed the target at the lowest tested loads

In [side-by-side runs on identical streams](../../results/capacity-at-latency-target/report.md#k5-against-nospec), NoSpec missed the target at 0.175 W1 and 0.081 W2 conversations/s per four-GPU engine (0.350 and 0.161 per node). Completion p95 ranged from 48.9 to 55.7 s on NoSpec and 16.9 to 20.8 s on K5. The study did not locate NoSpec's limit.

In a [separate paired capture](../../results/capacity-at-latency-target/tables/k5-nospec-paired.csv) of eight-turn conversations (W1), K5 finished 503 of 504 scheduled turns within 30 seconds. Without speculation, 392 of 504 finished on time. The engine without speculation was overloaded, so the deadline counts include queueing. The [timing comparison](../../results/capacity-at-latency-target/report.md#k5-against-nospec) below uses only turns with timings on both engines.

Over 502 matched W1 turns and 184 W2 turns, the geometric mean of K5 completion time divided by NoSpec completion time was 0.38 on W1 and 0.47 on W2. The 95% bootstrap intervals over conversations within each draw were 0.35 to 0.40 and 0.40 to 0.55. K5's per-turn decode rate was 2.5 to 2.6 times NoSpec's. NoSpec queueing and different output lengths affected the comparison. The published data cannot quantify the effect of larger running batches on NoSpec.

### The two workloads reached similar total prompt loads

Across both workloads on `2xtp4` K5, all 9 draws below 140K offered prompt tokens/s per replica passed. Only 3 of 9 passed from 141.9K to 156.1K. Offered prompt rate counts prepared prompt tokens for the measured conversations, including cached prefixes, divided by 360 s. W2 conversations carried about twice as many prompt tokens and arrived about half as often.

At about 142K offered prompt tokens/s per replica, uncached prefill differed substantially. The prefix cache served 85.5% of W1 prompt tokens and 74.6% of W2, leaving about 20.7K and 36.0K uncached tokens/s respectively. No window preempted a request. Each engine reported 40.8M key/value (KV) cache tokens at startup. Its 64-sequence limit at the longest W2 prompt plus 4,096 output tokens requires 28.7M tokens, so KV capacity could accommodate all 64. The mechanism behind the shared prompt-load range remains unknown.

At the highest loads where all runs passed, the two replicas saw 831 and 846 offered output tokens/s per GPU on W1 and 201 and 212 on W2, at 1,508 to 1,593 output tokens per turn. [Offered output rate](../../results/capacity-at-latency-target/tables/arms.csv) divides completed output tokens, including thinking, by 360 s and the engine's four GPUs. It applies only when every scheduled measured turn completed.

### K5 advanced about three tokens per draft step on real text

[Acceptance length](../../results/capacity-at-latency-target/report.md#speculative-acceptance-and-a-trace-replay-control) counts tokens advanced per draft step, including the token every step produces. Window averages cover loads above and below the latency limit. Each window had many requests in flight. Running batch sizes are unavailable.

| Workload | Measured conversations/s per replica or stream | `2xtp4` tokens/step | `dep8` tokens/step |
| --- | ---: | ---: | ---: |
| W1 | 0.175 to 0.531 | 2.90 to 3.00 | 2.93 to 2.97 |
| W2 | 0.081 to 0.186 | 3.05 to 3.20 | 3.12 to 3.18 |

A private request trace replayed with vLLM's `timed_trace` dataset gave 1.81 tokens per step (0.81 accepted draft tokens), against 2.96 (1.96 accepted) on real-text W1 prompts on the same engine. The replay sampled token IDs uniformly from the vocabulary, used the plain completions endpoint and forced output lengths. It had no NoSpec control. Those differences prevent isolating the effect of random tokens. [SPEED-Bench](https://arxiv.org/abs/2604.09557) found random inputs could shift acceptance in either direction and overstated speculative throughput on average in its tests. Use real-text prompts to size a speculative decoder.

### The eight-way engine had higher tail latency

With thinking on, one eight-way data- and expert-parallel engine (`dep8`) had [1.5 to 2.3 times the completion p95](../../results/capacity-at-latency-target/report.md#dep8-k5) of `2xtp4` at matched loads, comparing medians of runs on the same draw. On the same W1 draw at 0.539 conversations/s per node, `dep8` K5 took 58.0 to 60.7 s against 27.5 to 28.9 s. No tested `dep8` load passed all three runs.

The `dep8` prefix cache served 59% to 68% of W1 prompt tokens against 85.4% on `2xtp4`. Placing requests across ranks without session affinity may explain part of that gap. Attention backend, KV format, mixture-of-experts backend and sequence limits also differed. The comparison applies to complete configurations. The pass rule pooled both streams on `dep8` and required each replica to pass on `2xtp4`.

<a name="earlier-results"></a>
## How request concurrency and output length changed the rankings

### Layouts in cold and warm bursts

With speculation disabled, `2xtp4` generated 1.43 to 1.58 times the next-best layout's output rate for one cold request at each input length from 8K to 512K (258 versus 163 tokens/s per node for the runner-up `2xdep4` at 8K). Data- and expert-parallel (DEP) layouts led at higher concurrency. The layout comparison and [1M supplement](../../results/context-1m-output2048/report.md) report burst rates for the whole eight-GPU node. Each rate divides valid output tokens by the time from first dispatch to last completion of requests sent together.

| Input tokens | Highest tested request count where `2xtp4` led | Output tokens/s per node at 128 outstanding requests, `2xtp4` / DEP layouts |
| ---: | ---: | --- |
| 8,000 | 32 | 6,866 / 8,443 to 9,460 |
| 64,000 | 8 (repetition ranges overlap with `4xdep2`) | 2,571 / 5,948 to 6,530 |
| 128,000 | 4 | 1,494 / 4,471 to 4,805 |
| 512,000 | 2 | 408 / 1,557 to 1,683 |

The [layout comparison](../../results/fixed-comparison/README.md) tested 1 to 128 requests in powers of two. Cold requests used cache-busted prompts and generated 2,048 output tokens, except for 512 output tokens at 1M input. Values are medians of three repetitions. The [chart report](../../results/fixed-comparison/report/README.md) shades the range across repetitions.

![Cold burst output tokens per second per node by layout, input length and outstanding requests. DEP layouts led at 128 requests from 8K to 512K input.](../../results/fixed-comparison/report/cold-burst-rate.png)

[Full-size cold throughput chart](../../results/fixed-comparison/report/cold-burst-rate.png)

With 32 outstanding 128K-input requests, first output on `2xtp4` took 19.2 s against 4.6 to 4.7 s on the DEP layouts (median of three per-repetition medians). Reusing a cached prefix changed the ranking. At 32 outstanding requests and 128K to 512K input, `2xtp4` had the highest warm output throughput (3,385 to 4,167 tokens/s per node across layouts) and the slowest first output (about 0.9 to 1.4 s against 0.26 to 0.52 s).

<a name="k5-validation-with-thinking-off"></a>
### K5 validation on Fast and mixed traffic

Fast disables thinking. Think enables it. The [higher mixed load](../../results/finalist-validation/report.md#fixed-offered-traffic-constrains-completed-task-throughput) combined four Fast and two Think requests per second for two 60-second windows. A separate control ran four Fast requests per second for one 60-second window.

In each mixed window at six requests per second, a correct answer counted toward the [one-second request rate](../../results/finalist-validation/figures/task-rates.png) only if it finished within one second of dispatch and before the window closed.

| Measurement on `2xtp4` | K5 / NoSpec |
| --- | --- |
| [Fixed-output throughput](../../results/tuning-adaptation/README.md#static-dspark-k5-on-two-tp4-replicas) with 2,048 output tokens, three paired repetitions | 1.73× and 1.83× at 8K input with 1 and 8 requests, respectively, and 1.83× and 1.34× at 64K |
| Output-token throughput for natural-stop answers at about 8K input and 8 concurrent requests | 2.10× median, range 1.35 to 7.23× across five prompt blocks |
| [Correct answers within one second](../../results/finalist-validation/report.md#a-latency-limit-exposes-a-useful-work-benefit) at six requests/s, mixed Fast and Think | 1.087× and 1.092× (262 against 241 in the first window, 262 against 240 in the second) |
| Selected Fast quality panel, 200 tasks × 2 seeds | 71.25% K5 against 71.5% NoSpec, paired interval −2.75 to +2.00 percentage points |

The [fixed-output study](../../results/tuning-adaptation/README.md#static-dspark-k5-on-two-tp4-replicas) was inconclusive. At 64K input and one request, the three paired first-output latency ratios fell on both sides of the 1.05 limit.

In the [validation study](../../results/finalist-validation/report.md), natural-stop answers were short (3 to 16 tokens per single request), so prefill and cache history weigh heavily in those ratios. The five prompt blocks shared one engine history. Short load windows covered ten repeated questions. The selected panel tested only `2xtp4` and did not test whether K5 and NoSpec sample from the same distribution.

### Multi-turn load with forced output

With 400 forced output tokens and thinking off, K5 reduced completion p95 on both layouts. [Measured arrivals](../../results/sustained-speculation-layouts/tables/measured-arrivals.csv) cover one W1 arrival draw and two W2 draws. This study measured completion p95 over successful turns. [All measured turns finished](../../results/sustained-speculation-layouts/tables/cells.csv) in the windows below, including all 1,528 per configuration for W1.

| Configuration | W1 completion p95 at 0.531 conversations/s | W2 completion p95 at 0.322 to 0.331 conversations/s |
| --- | ---: | ---: |
| `2xtp4`, K5 | 4.17 s | 17.56 to 17.75 s |
| `2xtp4`, NoSpec | 10.51 s | 87.43 to 107.77 s |
| `dep8`, K5 | 5.36 s | 15.56 to 19.61 s |
| `dep8`, NoSpec | 8.39 s | 27.10 to 34.04 s |

Earlier versions labeled these loads 0.45 and 0.32, the generator's settings. K5 acceptance length ranged from 2.707 to 3.126. A cache-confounded client control left maximum sustainable rates unresolved. The capacity study counted unfinished turns as infinitely late and allowed up to 4,096 output tokens including thinking. The prompts and client also differed, so the two studies cannot isolate how output length affected W1 latency.

## Configurations for the six earlier 1017 studies

| Layout | Engines | GPUs per engine | Parallelism per engine | Attention backend | KV cache format |
| --- | ---: | ---: | --- | --- | --- |
| `2xtp4` | 2 | 4 | Tensor parallel 4 | `FLASHINFER_MLA_SPARSE_DSV41` | `fp8` |
| `4xdep2` | 4 | 2 | Data parallel 2, expert parallel 2 | `FLASHINFER_MLA_SPARSE_DSV41` | `fp8` |
| `2xdep4` | 2 | 4 | Data parallel 4, expert parallel 4 | `FLASHINFER_MLA_SPARSE_DSV41` | `fp8` |
| `dep8` | 1 | 8 | Data parallel 8, expert parallel 8 | `FLASHMLA_MEGA_ATTN_DSV41` | `fp8_ds_mla` |

The studies used the pinned image `vllm/vllm-openai@sha256:aeb580d55ee3dcccd7b5c78d7871326f367bee5cfd8ca8e411c253d7983a0046` (vLLM `0.33.0rc1.dev447+ge0d00e4b8`) and model revision `1bae0e1088993b9b82de08f59de5be5a34e42170`, with a 1,048,576-token sequence limit and prefix caching. K5 used probabilistic draft sampling, block rejection and adaptive verification off. The [configuration guide](../frozen-configurations.md) covers the NoSpec layout sweep. The [capacity configuration](../../results/capacity-at-latency-target/configuration.json) and [multi-turn configuration](../../results/sustained-speculation-layouts/configuration.json) give serving arguments and CPU placement for the two load studies. The [comparison contract](../comparison-contract.md) defines burst metrics.

## Studies

| Study | Configuration and workload | Recorded data | Checksums |
| --- | --- | --- | --- |
| [Capacity at a latency target](../../results/capacity-at-latency-target/report.md) | `2xtp4` K5, `2xtp4` NoSpec and `dep8` K5 with thinking on, natural output up to 4,096 tokens, two multi-turn workloads and a 30 s completion p95 target | 64 windows (46 node-level verdicts), a paired turn-level capture and two trace-replay controls, November 19 to 20, 2026 | [SHA256SUMS](../../results/capacity-at-latency-target/SHA256SUMS) |
| [Multi-turn load](../../results/sustained-speculation-layouts/report.md) · [Portability](../../results/sustained-speculation-layouts/PORTABILITY.md) | `2xtp4` and `dep8` with K5 on and off, thinking off and 400 forced output tokens | 39 core windows and one diagnostic covering acceptance and finite-window latency | [SHA256SUMS](../../results/sustained-speculation-layouts/SHA256SUMS) |
| [K5 validation](../../results/finalist-validation/README.md) · [Data dictionary](../../results/finalist-validation/DATA.md) | K5 against NoSpec on `2xtp4` in natural-stop bursts, open-loop load and a quality panel | November 8 to 9, 2026 | [SHA256SUMS](../../results/finalist-validation/SHA256SUMS) |
| [Tuning screens](../../results/tuning-adaptation/README.md) | DSpark K5, graph capture and prefill budget against matched baselines, fixed 2,048-token output | 12 comparisons, 72 repetitions, 324 requests | [SHA256SUMS](../../results/tuning-adaptation/SHA256SUMS) |
| [Layout comparison](../../results/fixed-comparison/README.md) | NoSpec with four layouts, 9 input lengths × 8 request counts cold and 4 lengths × 3 counts with a warm prefix | 336 combinations (288 cold, 48 warm), 1,008 repetitions, 29,508 requests | [SHA256SUMS](../../results/fixed-comparison/SHA256SUMS) |
| [1M-input supplement](../../results/context-1m-output2048/report.md) | 1M input with 2,048 output tokens, up from 512 at 1M in the layout comparison | 44 combinations, 132 repetitions, 3,552 requests | [SHA256SUMS](../../results/context-1m-output2048/SHA256SUMS) |

The [offline verification commands](../1214/README.md#verify-the-report-offline) check the sanitized tables and file hashes for all six studies. [vLLM issue 46910](https://github.com/vllm-project/vllm/issues/46910) tracks DSpark integration.

Each cell in the layout study combines a layout, prompt length, cache condition and request count. The [K5 validation checks](../../results/finalist-validation/REPRODUCE.md) recompute rates from recorded outcomes. The original prompts, responses and evaluator inputs are private. The public command cannot grade those answers again.

## Limits

- All measurements came from one node without fresh-node replication. They do not establish production reliability.
- Layouts and decoding paths changed as complete configurations. No study isolates a single backend or kernel.
- Load studies used fixed transcripts and unscored answers. Their rates cannot establish correct-task throughput.
- Finite bursts had no replenishment. Outstanding requests include queued work. The cold runs used separate cache namespaces without a verified flush. Layouts ran sequentially, leaving possible time drift.
