# Evaluation Targets

## Primary: gsm8k_qwen15b_best_of_n
Tests whether a selector can choose better answers from a fixed pool of sampled GSM8K reasoning responses at N=8 and, when available, N=64.
- **Metric**: `accuracy` (higher is better)
- **Run**: `bash scripts/evaluate.sh outputs/self_certainty/gsm8k_qwen15b.jsonl`

## Constraint: gsm8k_qwen15b_best_of_n
Selected outputs should remain extractable and should not improve only by favoring excessively long responses.
- **Metrics**: `valid_answer_rate` (higher is better), `mean_selected_tokens` (lower is better)
- **Run**: `bash scripts/evaluate.sh outputs/self_certainty/gsm8k_qwen15b.jsonl`

## Ablation: gsm8k_qwen15b_best_of_n
The selected method should improve over simple same-pool selection baselines rather than merely benefiting from the sample budget.
- **Metrics**: `accuracy_gain_vs_self_consistency` and `accuracy_gain_vs_first_answer` (higher is better)
- **Run**: `bash scripts/evaluate.sh outputs/self_certainty/gsm8k_qwen15b.jsonl`
