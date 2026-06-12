# Progress

## What Works

- Paper analysis is complete for the core claim: self-certainty scores generated responses from the model's full next-token distributions and combines ranks with answer voting.
- Implemented a GSM8K Best-of-N pipeline in `method/self_certainty.py` that writes candidate generations, extracted answers, confidence scores, and selections.
- Implemented `eval/evaluate_gsm8k.py`, which reads saved method artifacts and writes `scoring/scores.json` without importing from `method/`.
- Added scripts for download, method execution, baseline extraction, evaluation, and end-to-end reproduction.

## Results

- No reproduced scores yet. The first GPU job will run the method on a GSM8K subset with `N=8` candidates per question.

## Remaining

- Submit and inspect the first GPU job.
- If the method runs, compare Borda voting against first-answer, perplexity, and self-consistency baselines.
- If results are too noisy on the initial subset, increase the evaluated GSM8K subset size within budget.

## Issues

- The paper's main model, Llama-3.1-8B-Instruct, may be gated and is more expensive than needed for the first scaled reproduction.

## Deviations from Paper

- Model scale: the paper reports Table 1 with Llama-3.1-8B-Instruct. This workspace uses Qwen2.5-1.5B-Instruct from the shared cache for the initial reproduction because it is open and fits comfortably in the available budget. The algorithm is unchanged: sampled candidates are scored from full next-token distributions and selected by direct confidence or confidence-ranked voting.
- Dataset scale: the paper evaluates the full GSM8K validation/test setting with repeated trials. The first submitted job uses a subset to validate the environment and core claim before scaling.
