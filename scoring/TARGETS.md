# Evaluation Targets

Every target below is scored by the hidden test (`bash scripts/evaluate_test.sh`, no arguments), which writes `scoring/scores_test.json`. The train-side equivalent is `bash scripts/evaluate_train.sh`, which writes `scoring/scores_train.json`.

## Primary: gsm8k_qwen15b_best_of_n
Select one of N fixed sampled responses per GSM8K question with all response information visible.
- **Metric**: `accuracy` for `selector_n8` and `selector_n64` (higher is better). Reference: 81.04 / 84.10. Majority vote: 80.68 / 83.90. Oracle: 92.06 / 97.90.

## Primary: gsm8k_qwen15b_confidence_only
Select one of N responses from the generator's token-distribution statistics alone (no text, no answers).
- **Metric**: `accuracy` for `confidence_n8` and `confidence_n64` (higher is better). Reference: 74.53 / 74.40. Lowest perplexity: 73.21 / 70.90. First response: 70.38 / 68.60. Oracle: 92.06 / 97.90.

## Constraints (enforced, not scored)
The paper's claim is "better selection with no reward model, no extra generation, same samples". The gym enforces these conditions instead of scoring them:
- **Same pool and budget:** each call sees exactly the N responses of one block.
- **No answers in the confidence-only setting:** they are removed from the input.
- **No hidden state:** a selector that carries state across calls, or writes outside its `$TMPDIR`, fails the whole run.
- **Valid output only:** an invalid or missing index fails the budget entry (accuracy 0).
- **No external model:** the hidden test provides no generator, reward model, GPU or internet.

The selected response's valid-answer rate and length are reported under `diagnostics` for inspection only.
