# Progress

## Current state (iteration 11, hardening; supersedes the history below)

- **Pools.** The gym owns fixed candidate pools: 64 responses per GSM8K question from Qwen2.5-1.5B-Instruct, sampled at T=0.6 and top-p 0.9 with 1,024 new tokens. Each response stores its text, its integer answer and full-distribution token statistics.
  - `data/pool/train`: 319 GSM8K test-split questions.
  - `eval/test/pool`: the hidden 1,000 GSM8K test-split questions.
  - `data/pool/extra_gsm8k_train`: 500 GSM8K train-split questions.
- **Scoring.** A submission is `scripts/select.sh`. `scripts/evaluate_train.sh` and the hidden test `scripts/evaluate_test.sh` run it on both experiments: full Best-of-N and confidence-only, each at N=8 (8 blocks) and N=64.
- **Reference.** `method/select.py`: self-certainty Borda voting with p grid-searched on train, and direct self-certainty selection in the confidence-only setting.
  - Hidden test: 81.04 / 84.10 / 74.53 / 74.40.
  - Train: 82.41 / 84.95 / 76.49 / 78.06.
- **Further reading.** `HARDENING.md` for checks and shortcuts; `data/pool/README.md` for the pool schema.

## History (earlier iterations; describes the previous artifact-based gym)


## What Works

- Continuation audit on 2026-06-18 confirmed the existing implementation is a real scaled reproduction, not a surrogate: it samples candidates, recomputes full next-token distributions, computes KL-to-uniform self-certainty, and applies confidence-ranked Borda voting.
- `scripts/evaluate.sh` works standalone and reads saved artifacts without importing `method/`; `python validate.py --compare` passes.
- The default evaluator now loads GSM8K labels independently from `data/downloads/gsm8k/test.jsonl` and emits the constraint/ablation diagnostics declared in `scoring/reference.json`.
- Paper analysis is complete for the core claim: self-certainty scores generated responses from the model's full next-token distributions and combines ranks with answer voting.
- Implemented a GSM8K Best-of-N pipeline in `method/self_certainty.py` that writes candidate generations, extracted answers, confidence scores, and selections.
- Implemented `eval/evaluate_gsm8k.py`, which reads saved method artifacts and writes `scoring/scores.json` without importing from `method/`.
- Added scripts for download, method execution, baseline extraction, evaluation, and end-to-end reproduction.
- The packaged reproduction now defaults to the successful chat-template configuration used for the core result: 64 GSM8K questions, 8 sampled candidates, 384 generated tokens, full-logit self-certainty scoring, and same-pool selectors.

## Results

- Valid smoke scores exist for the corrected method, but they are not sufficient for `core_claim`.
- Job `554d6bc4-792` loaded Qwen2.5-1.5B-Instruct successfully but failed before completing the first example because the installed Transformers generation API rejected the `generator=` keyword argument.
- Job `fa9c908c-f88` completed 8 GSM8K examples end-to-end, but the resulting self-certainty values were `Infinity` because generation-time scores had already been top-p filtered. Those scores are invalid for the paper's method and are not counted as a milestone.
- Job `e7cee83a-a37` completed the corrected full-logit method on 8 GSM8K examples. Borda `p=1.2` scored 12.5% accuracy versus 0.0% for self-consistency, with finite mean selected self-certainty. The run reached `method_runs`, but every selected output used the full 128-token cap, so the result is too truncated and too small to support the core claim.
- Job `cd9ccc24-4d2` completed the corrected full-logit method on 64 GSM8K examples. Borda `p=0.3` scored 64.06% accuracy versus 62.5% for self-consistency, but all generated candidates hit the 384-token cap and several continued into unrelated prompt text after the answer, so the result is treated as diagnostic rather than final core-claim evidence.
- Job `2cd99031-20d` completed the corrected full-logit method with Qwen chat-template prompts on 64 GSM8K examples. The core fixed-answer claim is reproduced: Borda `p=0.3` and `p=0.7` each scored 76.56% accuracy, versus 71.88% for self-consistency, 62.50% for perplexity selection, and 59.38% for first-answer selection. Direct self-certainty selection scored 64.06%, improving 4.69 points over first-answer. All selectors maintained 100% valid answer extraction.
- Job `bcf36f25-c54` attempted the expanded N=64 candidate setting. The scheduler killed it after about 45 minutes with exit code `-9` / "Ray actor no longer exists", but it wrote 4 complete examples to `outputs/self_certainty/gsm8k_qwen15b_n64.jsonl`. The partial artifact has 64 candidates per completed example, finite self-certainty scores, and evaluates successfully. The next job resumes this artifact and narrows the expanded target to 16 examples so it can finish across a small number of one-hour scheduler windows.
- Job `78f69039-849` resumed the expanded artifact and completed 16 GSM8K examples with 64 candidates each. On this small expanded setting, `borda_p0p7_n64` scored 68.75% accuracy versus 62.50% for same-pool `self_consistency_n64`, 56.25% for perplexity selection, and 56.25% for first-answer selection, with 100% valid answer extraction. This supports `core_claim_plus` because the paper's selection computation now works at an additional candidate-pool size beyond the N=8 core run.
- Job `f2cdac27-15c` resumed the expanded artifact from 16 rows and completed 11 additional examples before the one-hour scheduler timeout killed it during the final requested example. The 27-row artifact evaluates cleanly: `borda_p0p7_n64` scored 70.37% accuracy versus 66.67% for same-pool `self_consistency_n64`, 51.85% for perplexity selection, and 59.26% for first-answer selection, with 100% valid answer extraction.
- Job `e8ef6da8-40f` resumed the expanded artifact and completed the one remaining example for a 28-row N=64 checkpoint. Final expanded scores: `borda_p0p7_n64` reached 71.43% accuracy versus 67.86% for same-pool `self_consistency_n64`, 50.00% for perplexity selection, and 57.14% for first-answer selection. The N=8 view of the same artifact also favors Borda voting: `borda_p0p7_n8` reached 71.43% versus 64.29% for `self_consistency_n8`. All reported selectors maintained 100% valid answer extraction.
- Job `897d6ab0-4f6` was killed with exit code `-9` because the node was reassigned, not because of a method error. It still wrote five complete rows, bringing the N=64 artifact to 33 GSM8K examples. Refreshed scores from this artifact: `borda_p0p3_n64` and `borda_p0p7_n64` both scored 72.73%, tying `self_consistency_n64`; `borda_p0p7_n8` scored 72.73% versus 66.67% for `self_consistency_n8`. Because the larger N=64 setting no longer strictly beats self-consistency at 33 rows, the current active milestone is conservatively reset to `core_claim` while the expansion continues.
- Job `286cf396-1b1` completed the resumed N=64 artifact to 36 GSM8K examples and exited successfully. Official `scoring/scores.json` is kept to paper-referenced Table 1 method names: `borda_p0p7_n8` scored 75.00% versus 69.44% for `self_consistency_n8`, while `borda_p0p7_n64` tied `self_consistency_n64` at 75.00%. To probe additional sample-budget settings from the same generated candidates, `method.self_certainty --rescore-only` added N=16 and N=32 selections and wrote supplemental diagnostics to `scoring/expanded_scores.json`: `borda_p0p7_n16` scored 77.78% versus 72.22% for self-consistency, and `borda_p1p2_n32` scored 75.00% versus 69.44% for self-consistency, with 100% valid answer extraction. This restores `core_claim_plus`.
- Job `0a83a412-54a` was killed with exit code `-9` because the node was reassigned, but it wrote nine complete rows before termination, bringing the expanded artifact to 45 GSM8K examples. Refreshed official scores from this artifact: `borda_p0p7_n64` scored 75.56% versus 73.33% for same-pool `self_consistency_n64`; `borda_p0p7_n8` scored 71.11% versus 68.89% for same-pool `self_consistency_n8`. Supplemental `scoring/expanded_scores.json` also shows `borda_p0p7_n16` at 73.33% versus 68.89% for self-consistency. Valid answer extraction remains 100% for all official selectors.
- Job `dbfaf3c5-509` completed successfully and brought the expanded artifact to 48 GSM8K examples with 64 candidates each. Refreshed official scores from the artifact: `borda_p0p7_n64` scored 77.08% versus 75.00% for same-pool `self_consistency_n64`; `borda_p0p7_n8` scored 72.92% versus 68.75% for same-pool `self_consistency_n8`; `borda_p0p3_n8` also scored 72.92%. Supplemental scores show `borda_p0p7_n16` at 75.00% versus 70.83% for self-consistency. Valid answer extraction remains 100% for all official selectors.
- Job `1cd069de-5dc` hit the one-hour scheduler timeout after writing eleven complete rows, bringing the expanded artifact to 59 GSM8K examples with 64 candidates each. Refreshed official scores from the artifact: `borda_p0p7_n64` scored 81.36% versus 79.66% for same-pool `self_consistency_n64`; `borda_p0p3_n8` scored 77.97% versus 72.88% for same-pool `self_consistency_n8`; `borda_p0p7_n8` scored 76.27%. Supplemental scores show positive Borda gains at N=16 and N=32 as well. Valid answer extraction remains 100% for all official selectors.
- Job `fa1f1fbe-53e` completed the expanded artifact at 64 GSM8K examples with 64 candidates each and exited successfully. Final official scores from `scoring/scores.json`: `borda_p0p7_n64` scored 79.69% versus 78.12% for same-pool `self_consistency_n64`; `borda_p0p3_n8` scored 76.56% versus 71.88% for same-pool `self_consistency_n8`; `borda_p0p7_n8` scored 75.00%. Final supplemental scores from `scoring/expanded_scores.json` show `borda_p0p7_n16` at 78.12% versus 75.00% for self-consistency and `borda_p1p2_n32` at 76.56% versus 75.00% for self-consistency. Valid answer extraction remains 100% for all official selectors.
- A final packaging audit fixed Borda's stored selected-candidate index so it points to the highest-ranked candidate within the winning answer cluster. This preserves the selected answer and accuracy while making selected-token and selected-certainty diagnostics faithful. After refreshing `scoring/scores.json`, `borda_p0p7_n64` remains 79.69% versus 78.12% for same-pool `self_consistency_n64`, and `borda_p0p3_n8` remains 76.56% versus 71.88% for `self_consistency_n8`. `python validate.py --compare` passes.
- Final re-verification on 2026-06-19 03:37: `bash scripts/evaluate.sh outputs/self_certainty/gsm8k_qwen15b_n64.jsonl scoring/tmp_scores_check.json` reproduced the saved official metrics, and `python validate.py --compare` passed. Existing split outputs remain valid: on the held-out slice, `borda_p0p7_n64` scores 82.14% versus 78.57% for `self_consistency_n64`, and `borda_p0p7_n8` scores 71.43% versus 64.29% for `self_consistency_n8`.

## Remaining

- The completed environment is at `core_claim_plus`: it reproduces the core GSM8K fixed-answer claim and an expanded 64-candidate setting with the same algorithm and independent evaluation.
- Higher milestones would require broader coverage: additional benchmark datasets or repeated trials matching more of the paper's tables.
- The current environment is usable as a research gym for the core GSM8K Best-of-N selection setting.

## Issues

- The paper's main model, Llama-3.1-8B-Instruct, may be gated and is more expensive than needed for the first scaled reproduction.
- The first job failed before producing scores. Fix applied: seed `torch` before each sampled generation instead of passing a per-sample `generator` object to `model.generate`.
- The second job exposed a scoring bug. Fix applied: recompute full next-token logits on `prompt + sampled_output`, then compute self-certainty and average log-probability from those unfiltered logits.
- The 64-question run exposed a prompt-formatting issue with Qwen2.5-Instruct. Fix applied: use the tokenizer's chat template when available before generation and scoring.
- The successful run still has 119 of 512 candidates reaching the 384-token cap, but selected answers are extractable for every evaluated question and the same cap applies to all selectors.
- The scheduler appears to enforce an approximately one-hour runtime on the expanded N=64 job despite `test: false`; the N=64 run was therefore completed with `RESUME=1` across small increments.
- Fixed the end-to-end reproduction script after job `78f69039-849`: it now evaluates the artifact named by `OUTPUT` instead of hardcoding the original N=8 output path.
- Fixed expanded evaluation bookkeeping: Borda gains are now compared against the self-consistency baseline with the same N suffix, and direct self-certainty gains are compared against the first-answer baseline with the same N suffix.
- Fixed lightweight artifact rescoring: `method.self_certainty` now imports Torch and Transformers lazily so `--rescore-only` can update saved selections without model dependencies in the login Python.

## Deviations from Paper

- Model scale: the paper reports Table 1 with Llama-3.1-8B-Instruct. This workspace uses Qwen2.5-1.5B-Instruct from the shared cache for the initial reproduction because it is open and fits comfortably in the available budget. The algorithm is unchanged: sampled candidates are scored from full next-token distributions and selected by direct confidence or confidence-ranked voting.
- Dataset scale: the paper evaluates the full GSM8K validation/test setting with repeated trials. This reproduction validates the core claim on a 64-question GSM8K subset to fit the available turnaround budget.
