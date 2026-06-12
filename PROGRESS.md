# Progress

## What Works

- Paper analysis is complete for the core claim: self-certainty scores generated responses from the model's full next-token distributions and combines ranks with answer voting.
- Implemented a GSM8K Best-of-N pipeline in `method/self_certainty.py` that writes candidate generations, extracted answers, confidence scores, and selections.
- Implemented `eval/evaluate_gsm8k.py`, which reads saved method artifacts and writes `scoring/scores.json` without importing from `method/`.
- Added scripts for download, method execution, baseline extraction, evaluation, and end-to-end reproduction.

## Results

- No valid reproduced scores yet.
- Job `554d6bc4-792` loaded Qwen2.5-1.5B-Instruct successfully but failed before completing the first example because the installed Transformers generation API rejected the `generator=` keyword argument.
- Job `fa9c908c-f88` completed 8 GSM8K examples end-to-end, but the resulting self-certainty values were `Infinity` because generation-time scores had already been top-p filtered. Those scores are invalid for the paper's method and are not counted as a milestone.

## Remaining

- Submit the corrected full-logit smoke job and inspect `outputs/self_certainty/gsm8k_qwen15b.jsonl` plus `scoring/scores.json`.
- If the method runs, compare Borda voting against first-answer, perplexity, and self-consistency baselines.
- If results are too noisy on the initial subset, increase the evaluated GSM8K subset size within budget.

## Issues

- The paper's main model, Llama-3.1-8B-Instruct, may be gated and is more expensive than needed for the first scaled reproduction.
- The first job failed before producing scores. Fix applied: seed `torch` before each sampled generation instead of passing a per-sample `generator` object to `model.generate`.
- The second job exposed a scoring bug. Fix applied: recompute full next-token logits on `prompt + sampled_output`, then compute self-certainty and average log-probability from those unfiltered logits.

## Deviations from Paper

- Model scale: the paper reports Table 1 with Llama-3.1-8B-Instruct. This workspace uses Qwen2.5-1.5B-Instruct from the shared cache for the initial reproduction because it is open and fits comfortably in the available budget. The algorithm is unchanged: sampled candidates are scored from full next-token distributions and selected by direct confidence or confidence-ranked voting.
- Dataset scale: the paper evaluates the full GSM8K validation/test setting with repeated trials. The first submitted job uses a subset to validate the environment and core claim before scaling.
