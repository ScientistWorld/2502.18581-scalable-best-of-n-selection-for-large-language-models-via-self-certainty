# Evaluation

## Metrics

- **Accuracy**: percentage of selected final answers that match the GSM8K gold answer after numeric normalization. Higher is better.
- **Valid answer rate**: percentage of selected outputs with an extractable numeric answer. Higher is better.
- **Mean selected tokens**: average length of the selected response. This is a constraint metric to discourage gains from simply selecting verbose outputs. Lower is better when accuracy is tied.
- **Selection gains**: accuracy difference versus answer-frequency voting or first valid sampled answer, computed from the same candidate pool. Higher is better.

## Baselines and Targets

The paper reports GSM8K Best-of-N accuracy for several same-pool selection strategies at multiple sample budgets. These values are recorded in `scoring/reference.json`.

## Evaluation Protocol

Use the GSM8K test split. Generate a fixed pool of sampled chain-of-thought responses per question with temperature `0.6` and top-p `0.9`, then evaluate all selectors on the same pool and sample-budget suffix. The evaluator reads saved candidate artifacts and selected outputs; it must not regenerate model responses or import code from `method/`.
