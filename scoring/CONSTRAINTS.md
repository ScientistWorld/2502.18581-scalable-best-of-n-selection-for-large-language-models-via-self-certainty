# Scientist Constraints

## Model
Use `Qwen/Qwen2.5-1.5B-Instruct` from `data/downloads/Qwen2.5-1.5B-Instruct` for the reproduced benchmark. The paper used Llama-3.1-8B-Instruct, but this gym fixes the smaller open model so improvements reflect selection methodology rather than a larger or more capable generator.

## Data
Use only the GSM8K test split in `data/downloads/gsm8k/test.jsonl` for scoring. Do not add external math datasets, train on GSM8K test labels, or replace the test set.

## Sample Budget
Use the sample budget identified by each scored method suffix: `*_n8` selectors may use only the first eight sampled candidates, and `*_n64` selectors may use only the fixed 64-candidate pool. Generation uses temperature `0.6`, top-p `0.9`, and the saved candidate artifact format consumed by `scripts/evaluate.sh`. Increasing beyond the declared suffix, using greedy-plus-sampling ensembles, or regenerating candidates during evaluation is not a valid improvement.

## Evaluation
All methods must be scored by `scripts/evaluate.sh`, which reads saved artifacts under `outputs/`. Evaluation code must not import from `method/` and must not call the generator.

## Compliance Checklist
- [ ] Generator is `Qwen/Qwen2.5-1.5B-Instruct`, not a larger or different model.
- [ ] Scoring uses GSM8K test data from `data/downloads/gsm8k/test.jsonl`.
- [ ] Each scored selector uses no more candidates than its `n8` or `n64` suffix allows.
- [ ] Generation settings are temperature `0.6` and top-p `0.9`.
- [ ] `scripts/evaluate.sh` produces the submitted `scoring/scores.json`.
