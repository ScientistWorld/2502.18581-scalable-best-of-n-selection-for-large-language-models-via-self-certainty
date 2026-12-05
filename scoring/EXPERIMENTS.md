# Experiment Overview

Both experiments use the same fixed pool: 64 sampled chain-of-thought responses per GSM8K question from Qwen2.5-1.5B-Instruct. The hidden test holds 1,000 questions; the visible train pool holds the other 319 GSM8K test-split questions. A method only chooses one response per instance, so differences in score are differences in selection, not in generation or compute. N=8 is averaged over the 8 disjoint 8-response blocks of every question; N=64 uses all responses.

## gsm8k_qwen15b_best_of_n (weight 0.5)
Establishes whether a reward-free selector picks correct answers more often than simple same-pool rules when everything about the responses is visible: question, texts, extracted answers and the generator's token-distribution statistics. It also checks whether this keeps up as the budget grows from 8 to 64 responses. Entries: `selector_n8`, `selector_n64`; metric `accuracy`.

## gsm8k_qwen15b_confidence_only (weight 0.5)
Establishes how well the generator's own distributional signals alone identify a correct response when answers cannot be compared. This stands in for open-ended generation, where voting over answers is impossible: the selector sees only per-response statistics of the token distributions, with no text and no answers. It also checks whether that signal holds up as N grows. Entries: `confidence_n8`, `confidence_n64`; metric `accuracy`.
