<!-- register: attribution record | reader: benchmark users | consumed: distinguish included files from external dependencies -->
# Third-party notices

The [repository licenses](licensing.md) cover original contributions. The following materials retain their upstream terms.

## Files included in this repository

- **DeepSeek.** The [1017 model card](../tests/fixtures/pinned-model-card.md) is a pinned copy of the [upstream README](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/README.md). Copyright (c) 2023 DeepSeek. Its relative `LICENSE` links refer to the upstream project. The [DeepSeek MIT notice](../tests/fixtures/model-card-LICENSE.txt) accompanies the fixture. The [sampling source record](../configs/sampling-source.json) gives the SHA-256 of the README. The [verifier](../reproduce/sampling_source.py) checks the fixture against that hash.
- **Corpus notices.** For the CPython library files and Jane Austen’s *Pride and Prejudice*, the two study packages include only provenance records and license texts. The prepared corpora and raw requests remain private.

| Study | Input revisions and hashes | Included notices |
| --- | --- | --- |
| Capacity at a latency target | [Sources](../results/capacity-at-latency-target/input-origin.json) | [CPython](../results/capacity-at-latency-target/licenses/CPython-LICENSE.txt) and [Project Gutenberg](../results/capacity-at-latency-target/licenses/Project-Gutenberg-LICENSE.txt) |
| Sustained speculation | [Sources](../results/sustained-speculation-layouts/input-origin.json) | [CPython](../results/sustained-speculation-layouts/licenses/CPython-LICENSE.txt) and [Project Gutenberg](../results/sustained-speculation-layouts/licenses/Project-Gutenberg-LICENSE.txt) |

## External inputs and software

- **Model weights.** The pinned DeepSeek V4.1 Flash [1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/1bae0e1088993b9b82de08f59de5be5a34e42170/LICENSE) and [1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/LICENSE) releases use the MIT License. Users obtain the weights separately.
- **Evaluation tasks.** The [finalist study](../results/finalist-validation/REPRODUCE.md#dataset-attribution-and-release-scope) used OpenAI’s [HumanEval](https://github.com/openai/human-eval/blob/b9453e8f1865df0a0057a1383767caa400acfbcf/LICENSE) and [GSM8K](https://github.com/openai/grade-school-math/blob/3101c7d5072418e28b9008a6636bde82a006892c/LICENSE) under MIT and [SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The published tables contain task identifiers and outcomes. Source questions, passages and generated programs are omitted. The [GSM8K downloader](../reproduce/gsm8k.py) retrieves the dataset and its license separately.
- **Serving and plotting.** [vLLM](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/LICENSE) and [vLLM Router](https://github.com/vllm-project/router/blob/v0.1.14/LICENSE) use Apache 2.0. Container images, drivers, profiling tools and packages installed from the [Hub](../configs/hub-linux-py312.lock), [Router](../configs/router-linux-py312.lock) and [plotting](../reproduce/report-requirements.txt) dependency lists have their own terms. The repository distributes references and installation instructions for these dependencies.
