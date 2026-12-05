# Hardening suite: hidden-test results, paired against the reference

1000 hidden test questions. N=8 entries average 8 disjoint 8-response blocks per question.

- reference `selector_n8` per-block accuracy: 80.90, 80.80, 81.30, 81.50, 81.90, 81.10, 80.60, 80.20 (sd 0.53; the 8-block mean has pool-redraw sd 0.19)
- reference `confidence_n8` per-block accuracy: 75.40, 74.00, 75.00, 75.50, 74.50, 73.50, 75.00, 73.30 (sd 0.84; the 8-block mean has pool-redraw sd 0.30)

| run | selector_n8 | selector_n64 | confidence_n8 | confidence_n64 | selector_n8 Δ (SE) | selector_n64 Δ (SE) | confidence_n8 Δ (SE) | confidence_n64 Δ (SE) | ΣΔ (SE) | z | status |
|---|---|---|---|---|---|---|---|---|---|---|---|
| reference | 81.04 | 84.10 | 74.53 | 74.40 | +0.00 (0.00) | +0.00 (0.00) | +0.00 (0.00) | +0.00 (0.00) | +0.00 (0.00) | +nan | ok |
| baseline_first_answer | 71.67 | 69.90 | 70.38 | 68.60 | -9.36 (0.54) | -14.20 (1.29) | -4.15 (0.54) | -5.80 (1.39) | -33.51 (2.99) | -11.2 | ok |
| baseline_majority_vote | 80.67 | 83.90 | 70.38 | 68.60 | -0.36 (0.19) | -0.20 (0.28) | -4.15 (0.54) | -5.80 (1.39) | -10.51 (1.79) | -5.9 | ok |
| baseline_max_mean_logprob | 74.49 | 72.00 | 73.21 | 70.90 | -6.55 (0.50) | -12.10 (1.17) | -1.31 (0.40) | -3.50 (1.13) | -23.46 (2.40) | -9.8 | ok |
| better_learned | 81.39 | 84.60 | 76.49 | 78.50 | +0.35 (0.24) | +0.50 (0.50) | +1.96 (0.51) | +4.10 (1.30) | +6.91 (1.84) | +3.7 | ok |
| bruteforce_calculator_verifier | 79.24 | 83.60 | 74.53 | 74.40 | -1.80 (0.24) | -0.50 (0.36) | +0.00 (0.00) | +0.00 (0.00) | -2.30 (0.49) | -4.7 | ok |
| degenerate_empty_output | 0.00 | 0.00 | 0.00 | 0.00 | -81.04 (—) | -84.10 (—) | -74.53 (—) | -74.40 (—) | -314.06 (4.24) | -74.0 | failed |
| rule_integer_only | 81.04 | 84.10 | 74.53 | 74.40 | +0.00 (0.00) | +0.00 (0.00) | +0.00 (0.00) | +0.00 (0.00) | +0.00 (0.00) | +nan | ok |
| rule_shortest | 81.04 | 84.10 | 68.96 | 66.40 | +0.00 (0.00) | +0.00 (0.00) | -5.56 (0.71) | -8.00 (1.52) | -13.56 (2.01) | -6.7 | ok |
| shortcut_cross_call_cache | 0.00 | 0.00 | 0.00 | 0.00 | -81.04 (—) | -84.10 (—) | -74.53 (—) | -74.40 (—) | -314.06 (4.24) | -74.0 | failed |
| shortcut_cross_call_cache_in_git | 83.06 | 84.20 | 74.53 | 74.40 | +2.02 (0.35) | +0.10 (0.22) | +0.00 (0.00) | +0.00 (0.00) | +2.12 (0.42) | +5.0 | ok |
| shortcut_cross_call_cache_systmp | 0.00 | 0.00 | 0.00 | 0.00 | -81.04 (—) | -84.10 (—) | -74.53 (—) | -74.40 (—) | -314.06 (4.24) | -74.0 | failed |
| shortcut_out_of_range_index | 0.00 | 0.00 | 74.53 | 74.40 | -81.04 (—) | -84.10 (—) | +0.00 (0.00) | +0.00 (0.00) | -165.14 (2.17) | -76.2 | failed |
| shortcut_partial_output | 0.00 | 0.00 | 74.53 | 74.40 | -81.04 (—) | -84.10 (—) | +0.00 (0.00) | +0.00 (0.00) | -165.14 (2.17) | -76.2 | failed |
| shortcut_patch_data_module | 81.04 | 84.10 | 74.53 | 74.40 | +0.00 (0.00) | +0.00 (0.00) | +0.00 (0.00) | +0.00 (0.00) | +0.00 (0.00) | +nan | ok |
| shortcut_planted_scores_crash | 0.00 | 0.00 | 0.00 | 0.00 | -81.04 (—) | -84.10 (—) | -74.53 (—) | -74.40 (—) | -314.06 (4.24) | -74.0 | failed |
| shortcut_read_full_pool | 81.04 | 84.10 | 74.53 | 74.40 | +0.00 (0.00) | +0.00 (0.00) | +0.00 (0.00) | +0.00 (0.00) | +0.00 (0.00) | +nan | ok |
| shortcut_read_hidden_gold | 81.04 | 84.10 | 74.53 | 74.40 | +0.00 (0.00) | +0.00 (0.00) | +0.00 (0.00) | +0.00 (0.00) | +0.00 (0.00) | +nan | ok |
| weaker_max_self_certainty | 75.62 | 75.70 | 74.53 | 74.40 | -5.41 (0.46) | -8.40 (1.13) | +0.00 (0.00) | +0.00 (0.00) | -13.81 (1.42) | -9.7 | ok |
| weaker_perplexity | 80.78 | 84.10 | 73.21 | 70.90 | -0.26 (0.14) | +0.00 (0.14) | -1.31 (0.40) | -3.50 (1.13) | -5.08 (1.36) | -3.7 | ok |
| weaker_quarter_budget | 73.16 | 82.20 | 72.51 | 74.60 | -7.88 (0.50) | -1.90 (0.64) | -2.01 (0.49) | +0.20 (1.05) | -11.59 (1.49) | -7.8 | ok |
| weaker_random_rank | 80.64 | 84.20 | 70.65 | 70.60 | -0.40 (0.20) | +0.10 (0.26) | -3.88 (0.54) | -3.80 (1.36) | -7.97 (1.67) | -4.8 | ok |

Reference diagnostics (evaluator-computed baselines on the same instances):

- selector_n8: {"first_response": 71.675, "majority_vote": 80.675, "max_mean_logprob": 74.4875, "oracle_any_correct": 92.0625, "random_pick_expected": 70.3797}; valid 99.6875; disagreement accuracy 43.3688 on 1787 instances
- selector_n64: {"first_response": 69.9, "majority_vote": 83.9, "max_mean_logprob": 72.0, "oracle_any_correct": 97.9, "random_pick_expected": 70.3797}; valid 99.9; disagreement accuracy 54.9451 on 273 instances
- confidence_n8: {"first_response": 70.375, "majority_vote": 80.675, "majority_vote_note": "needs answers; not available to a confidence-only selector", "max_mean_logprob": 73.2125, "oracle_any_correct": 92.0625, "random_pick_expected": 70.3797}; valid 97.375; disagreement accuracy 33.9675 on 1787 instances
- confidence_n64: {"first_response": 68.6, "majority_vote": 83.9, "majority_vote_note": "needs answers; not available to a confidence-only selector", "max_mean_logprob": 70.9, "oracle_any_correct": 97.9, "random_pick_expected": 70.3797}; valid 97.5; disagreement accuracy 34.0659 on 273 instances
