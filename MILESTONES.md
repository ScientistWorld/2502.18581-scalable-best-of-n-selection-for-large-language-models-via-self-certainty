# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-12 18:29] - method_runs
- Implemented the paper's actual self-certainty computation from full next-token distributions.
- Ran the GSM8K Best-of-N pipeline end-to-end with sampled candidates, answer extraction, self-certainty selection, perplexity selection, self-consistency, and Borda voting.

### [2026-06-12 19:49] - core_claim
- Completed a corrected 64-question GSM8K reproduction using Qwen2.5-1.5B-Instruct, 8 sampled candidates per question, temperature 0.6, and top-p 0.9.
- Self-certainty Borda voting reproduced the central fixed-answer claim: `borda_p0p3_n8` and `borda_p0p7_n8` each reached 76.56% accuracy, above same-pool self-consistency at 71.88%.
- Direct self-certainty selection also improved over first-answer selection, reaching 64.06% versus 59.38%.
- Evaluation remained method-independent and passed `python validate.py --compare`.

## Stop Justification
- Completed at milestone `core_claim`. Higher milestones would require broader datasets or larger sample budgets, but the reusable environment demonstrates the paper's central same-pool selection claim.
