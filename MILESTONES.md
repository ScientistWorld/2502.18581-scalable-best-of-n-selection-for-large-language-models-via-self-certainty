# Reproduction Milestones

**Current: method_runs**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-06-12 17:39] - none
- Read the paper and inspected the authors' code release.
- Implemented the self-certainty token-distribution score and Borda voting pipeline for a scaled GSM8K reproduction.
- Prepared scripts, environment setup, reference targets, and evaluation code for the first GPU job.

### [2026-06-12 17:54] - none
- Reviewed failed job `554d6bc4-792`: model loading succeeded, but generation failed because `model.generate` rejected the `generator` argument.
- Patched sampling seed control to use `torch.manual_seed` per sample and reduced the next smoke job to 8 GSM8K examples.

### [2026-06-12 18:00] - none
- Reviewed job `fa9c908c-f88`: the pipeline completed, but self-certainty scores were infinite because it used top-p-filtered generation scores.
- Patched the method to recompute unfiltered logits on each prompt-output sequence before scoring, matching the paper's self-certainty computation.

### [2026-06-12 18:07] - method_runs
- Reviewed job `e7cee83a-a37`: corrected self-certainty ran end-to-end on 8 GSM8K examples with finite full-logit scores and wrote `scoring/scores.json`.
- The smoke subset did not establish the core claim because every candidate hit the 128-token cap, so the next run increases the generation cap and subset size.

### [2026-06-12 18:56] - method_runs
- Reviewed job `cd9ccc24-4d2`: the 64-question run completed and Borda `p=0.3` slightly beat self-consistency.
- Found that all candidates hit the 384-token cap and sometimes continued after the answer, so the next run uses Qwen's chat template before considering `core_claim`.

## Stop Justification
- Not stopped.
