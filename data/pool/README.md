# Candidate pools

The gym owns fixed pools of sampled responses; selectors choose among them and never run the generator.

| pool | questions | gold | role |
|---|---|---|---|
| `data/pool/train/` | 319 GSM8K **test-split** questions | in `questions.jsonl` | visible train pool, same distribution as the hidden test, scored by `scripts/evaluate_train.sh` |
| `data/pool/extra_gsm8k_train/` | 500 GSM8K **train-split** questions | in `questions.jsonl` | extra labeled data, unscored; easier for this generator (about 81% of responses correct vs 71% on the test split) |
| `eval/test/pool/` (hidden) | the other 1,000 GSM8K test-split questions | sealed | hidden test |

Generation (identical for every pool; `data/build_pool.py`, `scripts/build_pools.sh`):
- **Generator:** Qwen2.5-1.5B-Instruct, chat template, with the prompt from `data.gsm8k.build_cot_prompt`.
- **Sampling:** 64 responses per question at temperature 0.6 and top-p 0.9, with no top-k and no repetition penalty, up to 1,024 new tokens. About 0.4% of responses hit the cap (`finished: false`).
- **Seeds:** fixed, one per question.
- **Scoring pass:** every response is re-scored with one teacher-forced pass of the same model. At every generated token (EOS included), statistics are taken of the model's full, untempered next-token distribution p over its V = 151,936 outputs.

Files: `questions.jsonl` (question order), `pool-XXX.jsonl.gz` (one record per question), `MANIFEST.json` (settings, counts, sha256 of each part).

## Record

```
{"id": "gsm8k_test_00012", "question": "...", "candidates": [64 x candidate]}
```

Candidate:

| field | meaning |
|---|---|
| `text` | decoded response |
| `answer` | final answer extracted from `text` (string of an integer) or `null`. Rule: the `#### <answer>` line, else the last `\boxed{}` holding a number, else an "answer is / answer:" phrase, else the last number. A declared answer that is not an integer counts as `null`, because GSM8K answers are integers. The scorers apply the same rule to the text themselves. |
| `num_tokens` | generated tokens, including EOS if present |
| `finished` | `false` if the response hit the 1,024-token cap |
| `stats` | for each per-token measure below: `mean`, `std`, `min`, `q10`, `q50`, `q90`, `max`, `bottom10_mean` and `top10_mean` (the means of the lowest and highest 10% of tokens) |
| `steps` | the response is split into newline-delimited reasoning steps. `n_tokens[k]` is the number of tokens in step k and `text_end[k]` the character offset in `text` where it ends. For each measure, a list of per-step means. |

Per-token measures (natural log; p = the distribution that produced the token):

| measure | definition |
|---|---|
| `kl_uniform` | KL(U ‖ p) = −(1/V) Σ_j log p_j − log V |
| `entropy` | −Σ_j p_j log p_j |
| `gini` | Σ_j p_j² |
| `logprob` | log p(sampled token) |
| `top1_logprob` | max_j log p_j |

Values are rounded to 4 decimals. A response's token-weighted average of a measure is Σ_k n_tokens[k]·step_mean[k] / Σ_k n_tokens[k], which equals `stats.<measure>.mean` up to rounding.

## What a selector sees

`data/pool.py` loads pools (`load_pool`) and cuts them into scoring instances (`instances(pool, n, setting)`) exactly as the evaluators do:
- **`full`:** question plus N complete candidate records.
- **`confidence_only`:** N records holding only `num_tokens`, `finished`, `stats` and `steps` (without `text_end`), with no text and no answer.
