# Evaluation

## Metrics

- **Accuracy**: percentage of selected final answers that match the GSM8K gold answer after numeric normalization. Higher is better.
- **Valid answer rate**: percentage of selected outputs with an extractable numeric answer. Higher is better.
- **Mean selected tokens**: average length of the selected response. This is a constraint metric to discourage gains from simply selecting verbose outputs. Lower is better when accuracy is tied.
- **Selection gains**: accuracy difference versus answer-frequency voting or first valid sampled answer, computed from the same candidate pool. Higher is better.

## Baselines and Targets

The paper reports GSM8K `N=8` accuracy for first valid answer, perplexity-based selection, self-consistency, direct confidence selection, and confidence-weighted voting. These values are recorded in `scoring/reference.json`.

## Evaluation Protocol

Use the GSM8K test split. Generate a fixed pool of `N=8` sampled chain-of-thought responses per question with temperature `0.6` and top-p `0.9`, then evaluate all selectors on that same pool. The evaluator reads saved candidate artifacts and selected outputs; it must not regenerate model responses or import code from `method/`.
