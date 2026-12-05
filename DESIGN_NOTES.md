> **Superseded (iteration 11).** This describes the earlier artifact-based gym (agent-written candidate artifacts, 28-question test slice). The current design is described in `DETAILS.md`, `briefing/` and `HARDENING.md`.

# Train/Test Evaluation Design Notes

## Checked

- Compared `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` for copy-paste mistakes. The test script now calls `eval.test`, writes `scoring/scores_test.json`, and keeps test metadata marked as the test slice.
- Checked for train/test cross-imports and stale output paths with `rg`; no cross-imports were found.
- Checked that `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Ran `bash -n` on both train/test wrapper scripts.
- Reviewed `scoring/reference.json` for paper-agreement metrics and required metric fields.

## Changed

- Fixed an artifact-spoofing hole: split evaluators no longer trust `row["gold"]` from the method artifact. They load GSM8K gold answers independently from `data/downloads/gsm8k/test.jsonl`.
- Fixed a second artifact-spoofing hole: accuracy is now scored from the candidate selected by `selection["index"]`, not from a free-form `selection["prediction"]` field. Invalid or missing selections count as failures instead of being skipped.
- Added `selection_candidate_match_rate` to penalize artifacts whose declared selected answer does not match the indexed candidate.
- Added `disagreement_accuracy`, which measures accuracy only on rows where the candidate pool has competing answer clusters. This makes simple majority/format shortcuts more visible.
- Removed `mean_selected_self_certainty` from the split outputs because it is unbounded and easy to game by editing artifact values. It remains in `scoring/reference.json` with coefficient `0.0` only so the legacy full `scoring/scores.json` continues to validate.
- Added required `description` fields to every active metric in `scoring/reference.json`.
- Changed the split design from a predictable 50/50 complement to a 45% visible train slice plus a separately salted 45% held-out test slice from the non-train rows, leaving a small buffer so test is not simply "not train."
- Made relative-gain metrics compute for every selector with the same `n` when the corresponding first-answer or self-consistency baseline exists.
- Updated wrapper scripts to pass the independent GSM8K data path into the evaluators. `evaluate_test.sh` also preserves compatibility with the prior three-argument form where the third argument is `scores_train.json`.

## Runtime Concerns For Runner Iteration

- `disagreement_accuracy` depends on enough rows having multiple plausible candidate answers. With very small artifacts, this metric may be noisy or zero for some `n` values; inspect the realized disagreement counts after running.
- The hardened evaluator requires `data/downloads/gsm8k/test.jsonl` or an explicit `--data` path. If the download step fails, both train and test evaluation will fail early instead of silently trusting artifact gold answers.
- `mean_selected_tokens` remains a weak artifact-derived verbosity constraint. It is low weight and not a core benefit metric, but future runner iterations should confirm it does not dominate aggregate scoring.
- I did not run train/test evaluators or generate any scores in this iteration, per the editing-only instruction.
