# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-12 18:29] - method_runs
- Implemented the paper's actual self-certainty computation from full next-token distributions.
- Ran the GSM8K Best-of-N pipeline end-to-end with sampled candidates, answer extraction, self-certainty selection, perplexity selection, self-consistency, and Borda voting.

### [2026-06-12 19:49] - core_claim
- Completed a corrected 64-question GSM8K reproduction using Qwen2.5-1.5B-Instruct, 8 sampled candidates per question, temperature 0.6, and top-p 0.9.
- Self-certainty Borda voting reproduced the central fixed-answer claim: `borda_p0p3_n8` and `borda_p0p7_n8` each reached 76.56% accuracy, above same-pool self-consistency at 71.88%.
- Direct self-certainty selection also improved over first-answer selection, reaching 64.06% versus 59.38%.
- Evaluation remained method-independent and passed `python validate.py --compare`.

### [2026-06-18 20:37] - core_claim_plus
- Completed an additional N=64 candidate-pool setting on 16 GSM8K examples by resuming the expanded artifact across scheduler windows.
- `borda_p0p7_n64` reached 68.75% accuracy versus 62.50% for same-pool `self_consistency_n64`, while maintaining 100% valid answer extraction.
- Fixed the scoring scripts so expanded-run metrics are written from the requested artifact and N-specific gains are compared against matching N-specific baselines.

### [2026-06-18 21:39] - core_claim_plus
- Extended the N=64 candidate-pool artifact to 27 completed GSM8K examples before the scheduler timeout killed the run during the last requested example.
- The updated 27-row scores still support the expanded setting: `borda_p0p7_n64` reached 70.37% accuracy versus 66.67% for same-pool `self_consistency_n64`, with 100% valid answer extraction.
- The next submission resumes the same artifact and targets the one missing example needed for the 28-row expanded checkpoint.

### [2026-06-18 22:05] - core_claim_plus
- Completed the 28-row N=64 expanded checkpoint.
- `borda_p0p7_n64` reached 71.43% accuracy versus 67.86% for same-pool `self_consistency_n64`, 50.00% for perplexity selection, and 57.14% for first-answer selection.
- `python validate.py --compare` passed with method-independent evaluation and artifact-derived scores.

## Stop Justification
- Completed at milestone `core_claim_plus`. The environment now demonstrates the paper's core fixed-answer Best-of-N claim at N=8 and an additional N=64 candidate-pool setting; higher milestones would require more datasets or broader table coverage rather than fixing a remaining environment issue.
