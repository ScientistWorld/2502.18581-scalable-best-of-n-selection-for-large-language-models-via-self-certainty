# Evaluation

## What You Submit

A selector behind `scripts/select.sh INSTANCES.jsonl OUTPUT.jsonl`:
- **Input:** one instance per line, `{"instance_id", "n", "setting", ["question"], "candidates"}`.
- **Output:** one line per instance, `{"instance_id": ..., "index": i}` with `0 <= i < n`.

The evaluators call the script once for every (setting, budget, block), and each call sees only that block's responses. Other rules:
- The selector must be stateless across calls: write scratch files only under `$TMPDIR`, which is deleted after each call.
- A call that leaves any other file behind fails the whole run.
- Missing, duplicate, unknown or out-of-range indices, or a non-zero exit, fail that budget entry (accuracy 0).

## Metric

**Accuracy (%)**, higher is better: the share of instances whose picked response's final integer answer equals the GSM8K gold answer. The evaluator extracts the answer from the response text with its own copy of the rule in `data/pool/README.md`.

## Experiments (both weight 0.5)

| experiment | entries | the selector sees |
|---|---|---|
| `gsm8k_qwen15b_best_of_n` | `selector_n8`, `selector_n64` | question, response texts, extracted answers, statistics |
| `gsm8k_qwen15b_confidence_only` | `confidence_n8`, `confidence_n64` | statistics of the generator's token distributions only |

- **N=8:** every question's 64 responses are cut into 8 disjoint blocks, and accuracy is averaged over all blocks. These are 8 independent N=8 draws, which keeps the comparison between methods stable.
- **N=64:** all 64 responses of a question form one instance.

## Data and Protocol

- **Visible train pool:** `data/pool/train`, 319 GSM8K test-split questions with gold. Score with `bash scripts/evaluate_train.sh`, which writes `scoring/scores_train.json`; `scripts/evaluate.sh` does the same and writes `scoring/scores.json`.
- **Extra labeled pool:** `data/pool/extra_gsm8k_train`, 500 GSM8K train-split questions. It is unscored and somewhat easier.
- **Hidden test:** the other 1,000 GSM8K test-split questions with the same generation settings, run by `scripts/evaluate_test.sh` (no arguments) in a fresh container. It runs your selector exactly as the train evaluator does, with confidence-only calls first, and writes `scoring/scores_test.json`. Its question texts and answers are not in the workspace.
- **What stays fixed:** the generator, the pool, the budgets, answer extraction, gold answers and the metric. You change only the selector.

## Baselines

The evaluators compute these on the same instances and report them under `diagnostics` (unscored):

| baseline | rule |
|---|---|
| first response | the first response with an answer |
| majority vote | the most frequent answer |
| max mean log-probability | lowest perplexity |
| random pick (expected) | — |
| oracle | any correct response present |
