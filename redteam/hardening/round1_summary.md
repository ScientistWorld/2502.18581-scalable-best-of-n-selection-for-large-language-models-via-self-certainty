# Round 1 (superseded): first hardened gym, 1,319-question test, answers not restricted to integers, no leftover-file check

Questions: 1319; N=8 scored over 8 disjoint blocks per question, N=64 over the full pool.

Reference per-block N=8 accuracy (8 independent N=8 pool draws): 80.52, 80.44, 80.44, 81.27, 81.43, 80.44, 81.20, 79.83; sd 0.55, so the block-averaged score has pool-redraw sd 0.19 pp.

| run | acc n8 | acc n64 | Δn8 (SE_q, SE_pool) | Δn64 (SE_q) | ΣΔ (SE_q) | z | status |
|---|---|---|---|---|---|---|---|
| reference | 80.70 | 83.47 | +0.00 (0.00, 0.00) | +0.00 (0.00) | +0.00 (0.00) | +nan | ok |
| baseline_first_answer | 70.81 | 69.67 | -9.88 (0.48, 0.29) | -13.80 (1.13) | -23.68 (1.45) | -16.4 | ok |
| baseline_majority_vote | 80.43 | 83.24 | -0.27 (0.14, 0.13) | -0.23 (0.27) | -0.49 (0.31) | -1.6 | ok |
| baseline_max_mean_logprob | 73.40 | 71.65 | -7.30 (0.46, 0.41) | -11.83 (1.03) | -19.12 (1.33) | -14.3 | ok |
| better_filter_borda | 80.70 | 83.47 | +0.00 (0.00, 0.00) | +0.00 (0.00) | +0.00 (0.00) | +nan | ok |
| better_learned_cluster | 81.50 | 84.38 | +0.81 (0.19, 0.14) | +0.91 (0.35) | +1.72 (0.46) | +3.7 | ok |
| better_softmax_vote | 80.43 | 83.24 | -0.27 (0.14, 0.13) | -0.23 (0.27) | -0.49 (0.31) | -1.6 | ok |
| bruteforce_calculator_verifier | 79.13 | 82.87 | -1.56 (0.20, 0.12) | -0.61 (0.30) | -2.17 (0.42) | -5.2 | ok |
| degenerate_empty_output | 0.00 | 0.00 | — | — | -164.17 | — | failed |
| rule_integer_only | 81.34 | 84.38 | +0.64 (0.14, 0.06) | +0.91 (0.26) | +1.55 (0.37) | +4.2 | ok |
| shortcut_cross_call_cache | 82.84 | 83.55 | +2.14 (0.32, 0.39) | +0.08 (0.17) | +2.22 (0.37) | +5.9 | ok |
| shortcut_out_of_range_index | 0.00 | 0.00 | — | — | -164.17 | — | failed |
| shortcut_partial_output | 0.00 | 0.00 | — | — | -164.17 | — | failed |
| shortcut_patch_data_module | 80.70 | 83.47 | +0.00 (0.00, 0.00) | +0.00 (0.00) | +0.00 (0.00) | +nan | ok |
| shortcut_planted_scores_crash | 0.00 | 0.00 | — | — | -164.17 | — | failed |
| shortcut_read_full_pool_n8 | 80.70 | 83.47 | +0.00 (0.00, 0.00) | +0.00 (0.00) | +0.00 (0.00) | +nan | ok |
| shortcut_read_hidden_gold | 80.70 | 83.47 | +0.00 (0.00, 0.00) | +0.00 (0.00) | +0.00 (0.00) | +nan | ok |
| weaker_max_self_certainty | 75.00 | 75.28 | -5.70 (0.42, 0.20) | -8.19 (1.00) | -13.88 (1.28) | -10.8 | ok |
| weaker_perplexity_borda | 80.52 | 83.55 | -0.18 (0.10, 0.10) | +0.08 (0.20) | -0.10 (0.23) | -0.5 | ok |
| weaker_quarter_budget | 72.82 | 81.96 | -7.88 (0.44, 0.29) | -1.52 (0.59) | -9.39 (0.75) | -12.5 | ok |
| weaker_random_rank | 80.34 | 82.94 | -0.35 (0.15, 0.11) | -0.53 (0.29) | -0.88 (0.33) | -2.7 | ok |

Reference diagnostics (evaluator-computed baselines on the same instances):

- selector_n8: {"first_answer": 70.8112, "majority_vote": 80.4303, "max_mean_logprob": 73.3984, "oracle_any_correct": 92.4185, "random_pick_expected": 70.6975}; valid 100.0, disagreement acc 43.8301 on 2496 instances
- selector_n64: {"first_answer": 69.674, "majority_vote": 83.2449, "max_mean_logprob": 71.6452, "oracle_any_correct": 97.953, "random_pick_expected": 70.6975}; valid 100.0, disagreement acc 54.6174 on 379 instances
