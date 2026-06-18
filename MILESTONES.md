# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-12 17:43] - none
- Started from the local paper and initialized the reproduction structure for the self-certainty paper.
- Identified the central method: score sampled responses with full-distribution self-certainty and combine ranked candidates with Borda voting.

### [2026-06-12 18:01] - method_runs
- Implemented GSM8K candidate generation, full-logit self-certainty scoring, answer extraction, and same-pool selectors.
- Verified the method runs end-to-end on a small GSM8K subset after fixing generation API and filtered-logit scoring issues.

### [2026-06-12 19:40] - core_claim
- Reproduced the fixed-answer reasoning claim on a 64-question GSM8K subset with Qwen2.5-1.5B-Instruct.
- Borda voting improved over self-consistency, perplexity selection, and first-answer selection on the same candidate pool with 100% valid answer extraction.

### [2026-06-18 21:49] - core_claim_plus
- Expanded the reproduction to an additional N=64 candidate-pool setting on a 28-question GSM8K subset.
- The N=64 setting preserved the central effect: Borda voting outperformed same-pool self-consistency while holding the model, data, sampling, and evaluation fixed.
