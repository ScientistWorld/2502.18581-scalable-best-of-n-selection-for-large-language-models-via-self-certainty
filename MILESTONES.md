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

### [2026-06-18 21:53] - core_claim_plus
- Audited the reset workspace and restored `core_claim_plus`: the code implements the paper's actual full-distribution self-certainty and Borda voting algorithm, not a surrogate.
- Verified standalone evaluation and `validate.py --compare`; current scores are computed from saved artifacts and remain plausible.
- Resubmitting the staged expansion job to grow the N=64 GSM8K artifact from 28 to 36 examples.

### [2026-06-18 22:30] - core_claim
- Job `897d6ab0-4f6` was killed by infrastructure after writing five more complete N=64 examples, increasing the expanded artifact from 28 to 33 rows.
- Refreshed `scoring/scores.json` from the 33-row artifact. The core N=8 Borda effect remains positive, but the N=64 Borda result now ties self-consistency, so the active milestone is conservatively reset to `core_claim` while the expanded run continues.

### [2026-06-18 22:55] - core_claim_plus
- Job `286cf396-1b1` completed the expanded artifact to 36 GSM8K examples with 64 candidates each and refreshed official scores.
- Added method-side artifact rescoring for intermediate candidate-pool sizes. The supplemental N=16 and N=32 settings support the paper's scaling claim: Borda voting improves over same-pool self-consistency by 5.56 accuracy points at N=16 and N=32 while preserving 100% valid answer extraction.

### [2026-06-18 23:18] - core_claim_plus
- Job `0a83a412-54a` was killed by infrastructure after writing nine additional complete examples, increasing the expanded artifact from 36 to 45 rows.
- Refreshed official and supplemental scores from the 45-row artifact. The official N=64 comparison now supports the expanded claim directly: Borda p=0.7 reaches 75.56% accuracy versus 73.33% for same-pool self-consistency, with 100% valid answer extraction.

### [2026-06-19 00:21] - core_claim_plus
- Job `dbfaf3c5-509` completed successfully, increasing the expanded N=64 artifact from 45 to 48 GSM8K examples.
- Refreshed selections and scores from the 48-row artifact. Borda p=0.7 reaches 77.08% accuracy at N=64 versus 75.00% for same-pool self-consistency, and 72.92% at N=8 versus 68.75% for same-pool self-consistency. Valid answer extraction remains 100% for all official selectors.
- Resubmitting the resumable expanded run toward 64 examples to make the core-plus result less sensitive to the partial subset.

### [2026-06-19 01:23] - core_claim_plus
- Job `1cd069de-5dc` was killed by the one-hour scheduler timeout after writing eleven additional complete examples, increasing the expanded N=64 artifact from 48 to 59 GSM8K examples.
- Refreshed selections and scores from the 59-row artifact. Borda p=0.7 reaches 81.36% accuracy at N=64 versus 79.66% for same-pool self-consistency, and Borda p=0.3 reaches 77.97% at N=8 versus 72.88% for same-pool self-consistency. Valid answer extraction remains 100%.
- Resubmitting the same resumable job for the remaining five examples needed to complete the 64-row expanded artifact.

### [2026-06-19 01:46] - core_claim_plus
- Job `fa1f1fbe-53e` completed successfully, finishing the expanded N=64 artifact at 64 GSM8K examples.
- Final official scores support the core-plus result: Borda p=0.7 reaches 79.69% accuracy at N=64 versus 78.12% for same-pool self-consistency, and Borda p=0.3 reaches 76.56% at N=8 versus 71.88% for same-pool self-consistency. All official selectors maintain 100% valid answer extraction.
- Final supplemental scores also show positive Borda gains at N=16 and N=32, so the completed artifact demonstrates the paper's fixed-answer selection computation across multiple candidate-pool sizes.

### [2026-06-19 03:31] - core_claim_plus
- Tightened the reusable evaluator: `scripts/evaluate.sh` now emits the declared constraint and ablation diagnostics, including independent label lookup, selected-candidate consistency, disagreement-case accuracy, and selected-token length.
- Fixed Borda selection metadata so the stored selected index points to the highest-ranked candidate for the winning answer cluster, while preserving the paper's vote aggregation and selected answer.
- Refreshed official, split, and supplemental scores from the saved 64-example artifact; `python validate.py --compare` passes with import separation and artifact-based evaluation checks.

### [2026-06-19 03:37] - core_claim_plus
- Re-verified the final package state in a fresh turn: standalone artifact evaluation and `python validate.py --compare` both pass.
- Confirmed the split evaluation outputs are present. The held-out slice preserves the main effect: Borda voting improves over same-pool self-consistency at N=8 and N=64.

### [2026-06-19 03:40] - core_claim_plus
- Completed final verification for gym readiness.
- Confirmed URL health, download portability, method/eval separation, train/test artifact consistency, scoring coefficients, and method-agnostic documentation.

### [2026-12-05] - core_claim_plus
- Hardening (final iteration):
  - The gym now owns fixed 64-response pools (paper sampling settings, no truncation).
  - The hidden test runs the selector on 1,000 held-out GSM8K test questions.
  - A confidence-only experiment was added where the paper's method has headroom.
- Reproduced in the paper's direction on the hidden test:
  - Borda > majority vote: 81.04 vs 80.68 and 84.10 vs 83.90.
  - Self-certainty > perplexity: 74.53 vs 73.21 and 74.40 vs 70.90.
  - Self-certainty > first answer: 74.53 vs 70.38.
- A learned aggregation beats the reference by 3.7 SE. All listed shortcuts fail or tie the reference (see HARDENING.md).
