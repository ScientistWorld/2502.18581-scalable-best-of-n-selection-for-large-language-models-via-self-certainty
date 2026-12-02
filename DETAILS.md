# Overview

- **Paper ID:** 2502.18581
- **Title:** Scalable Best-of-N Selection for Large Language Models via Self-Certainty
- **Domain:** Large Language Models / Test-Time Reasoning
- **TL;DR:** The paper selects better sampled LLM responses by scoring how peaked the model's own token distributions are, then using that score directly or as a rank weight in answer voting.

## Short Summary

Best-of-N sampling can improve LLM reasoning, but reward models are expensive and majority voting is limited to tasks with comparable final answers. This paper proposes self-certainty, an internal confidence score computed from the model's next-token probability distributions during generation. For math-style tasks, the score is combined with Borda voting over extracted answers. The reported results show improved GSM8K, MATH, LiveBench-Math, and CRUXEval-O selection accuracy versus first-answer, perplexity, and self-consistency baselines.

## Key Results

- On GSM8K with Llama-3.1-8B-Instruct at `N=8`, Table 1 reports 89.57% accuracy for Borda voting with `p=0.3` versus 89.42% for self-consistency and 87.01% for perplexity selection.
- On MATH at `N=64`, Table 1 reports 64.10% accuracy for Borda voting with `p=1.2` versus 63.40% for self-consistency.
- Direct self-certainty selection improves over first-answer and perplexity on several reported settings, while Borda voting gives the strongest fixed-answer results.

---

# Problem Definition

## Research Question

How can an LLM choose the best answer from multiple sampled responses at test time without training or running an external reward model?

## Why It Matters

Best-of-N sampling can improve reasoning accuracy, but expensive reward models and answer-only voting are not always practical. A good selector should improve accuracy over a single sampled answer, scale with more candidates, and remain usable on fixed-answer reasoning tasks where final answers can be checked.

## Success Criteria

A successful system generates multiple candidate responses for each problem, selects one candidate under a fixed sample budget, and achieves higher answer accuracy than simple baselines such as the first valid sampled answer, average log-probability/perplexity selection, and majority voting. It should report invalid-answer rate and use the same generated candidate pool for every selector.

---

# Paper's Method

## Key Contribution

The paper introduces self-certainty, a reward-free confidence score for LLM generations, and combines it with Borda-style voting for Best-of-N selection.

## Approach

For each generated token position, the method looks at the model's full next-token probability distribution and measures how far that distribution is from uniform using a KL-divergence-style score. The sentence score is the average token score:

`SC = -(1 / nV) * sum_i sum_j log(V * p_ij)`.

For fixed-answer tasks, the method ranks all sampled responses by self-certainty and assigns each response a rank-based vote `(N - rank + 1)^p` to its extracted final answer. The answer with the largest accumulated vote is selected. Setting `p=0` recovers ordinary majority voting; larger `p` gives more influence to higher-certainty responses.

## Main Claims

- Primary: self-certainty is an efficient internal quality signal for Best-of-N selection and improves over first-answer and perplexity-based selection.
- Primary: self-certainty-weighted Borda voting improves over ordinary self-consistency on fixed-answer reasoning tasks.
- Secondary: the same confidence signal scales with larger `N`, is less biased by response length than common probability scores, and generalizes to open-ended code generation where exact answer voting is not applicable.

---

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

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 26m | **GPU**: 1.7h
- **Jobs**: 5 total (4 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

### [2026-06-12 19:52] - core_claim
- Reviewed job `2cd99031-20d`: the chat-template run completed on 64 GSM8K questions with full-logit self-certainty scoring and 8 sampled candidates per question.
- Borda voting with self-certainty ranks reached 76.56% accuracy for `p=0.3` and `p=0.7`, versus 71.88% for same-pool self-consistency and 59.38% for first-answer selection.
- The run maintained 100% valid answer extraction, so the core claim is reproduced on the scaled accessible setting.

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

### Iteration 2: gpt-5.5
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

### Iteration 2: gpt-5.5
- **Milestone**: `method_runs` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h
- **Jobs**: 5 total (4 completed, 1 failed)

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 12m | **GPU**: 2.8h
- **Jobs**: 9 total (6 completed, 3 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 44m | **GPU**: 3.6h
- **Jobs**: 15 total (9 completed, 6 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 15 total (9 completed, 6 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 8m | **GPU**: 0.0h
- **Jobs**: 15 total (9 completed, 6 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 5m | **GPU**: 0.0h
- **Jobs**: 17 total (11 completed, 6 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 1m | **GPU**: 0.0h
- **Jobs**: 17 total (11 completed, 6 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 17 total (11 completed, 6 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 17 total (11 completed, 6 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 13m | **GPU**: 0.9h
- **Jobs**: 18 total (12 completed, 6 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**
