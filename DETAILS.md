# Overview

- **Paper ID:** 2502.18581
- **Title:** Scalable Best-of-N Selection for Large Language Models via Self-Certainty
- **Domain:** Large Language Models / Test-Time Reasoning
- **TL;DR:** Pick better sampled LLM responses by scoring how peaked the model's own token distributions are, either directly or as a rank weight in answer voting.

## Short Summary

Best-of-N sampling improves LLM reasoning, but reward models are expensive and majority voting needs comparable final answers. The paper proposes self-certainty, the average KL divergence of the model's next-token distributions from uniform, as an internal confidence score. For math-style tasks it combines the score with Borda voting over extracted answers. It reports gains over first-answer, perplexity and self-consistency baselines on GSM8K, MATH, LiveBench-Math and CRUXEval-O, plus generalization to code generation.

## This Gym

- **Generator and pools:** Qwen2.5-1.5B-Instruct instead of the paper's Llama-3.1-8B-Instruct. Fixed pools of 64 responses per GSM8K question.
- **Split:** a hidden test of 1,000 GSM8K test questions; the other 319 are visible.
- **Two experiments:** full Best-of-N selection, and confidence-only selection (no text or answers visible). Each is scored at N=8 and N=64.

## Key Results

| | paper (Llama-3.1-8B-Instruct, GSM8K) | this gym (hidden test) |
|---|---|---|
| Borda vs self-consistency, N=8 | 89.57 vs 89.42 | 81.04 vs 80.68 |
| Borda vs self-consistency, N=64 | 91.07 vs 90.99 | 84.10 vs 83.90 |
| Self-certainty vs perplexity, N=8 | 87.32 vs 87.01 | 74.53 vs 73.21 |
| Self-certainty vs perplexity, N=64 | 88.90 vs 87.81 | 74.40 vs 70.90 |
| Self-certainty vs first answer, N=8 | 87.32 vs 82.08 | 74.53 vs 70.38 |

---

# Problem Definition

## Research Question

Given several responses sampled from a language model for the same reasoning problem, how can one pick a good one using only what the generator itself provides? That means no trained reward model or verifier, no external tools, and no extra generation.

## Why It Matters

Best-of-N sampling raises reasoning accuracy, but the usual selectors have costs:
- Reward models are expensive and brittle.
- Majority voting over final answers needs answers that can be compared exactly, so it does not carry over to open-ended outputs.

A selector that reads the generator's own signals is cheap. It applies wherever the generator's output distribution is available, and it should keep improving as more samples are drawn.

## Setting in This Gym

- **Task:** GSM8K grade-school math problems; the answers are integers.
- **Generator:** Qwen2.5-1.5B-Instruct. It produced a fixed pool of 64 chain-of-thought responses per question (temperature 0.6, top-p 0.9).
- **Inputs:** for every response the pool stores its text and extracted answer, plus statistics of the generator's full next-token distribution at every generated token (summaries and per-reasoning-step means). The schema is in `data/pool/README.md`.
- **Output:** a selector receives N responses for a question (N = 8 or 64) and returns the index of the one it picks.
- **Two settings:**
  - Everything visible: question, texts, answers, statistics.
  - Confidence only: the generator's statistics only, with no text and no answers. This stands in for open-ended tasks where answers cannot be compared.

## Success Criteria

A better selector picks correct responses more often than first-sample, perplexity and majority-vote style baselines on held-out questions it has never seen. It must stay within the sample budget N of each instance, and it should improve as N grows from 8 to 64.

---

# Paper's Method

## Key Contribution

The paper introduces self-certainty, a reward-free confidence score for LLM generations, and combines it with Borda-style voting for Best-of-N selection.

## Approach

At each generated token position the method takes the model's full next-token distribution and measures how far it is from uniform, using KL(U ‖ p). A response's self-certainty is the average of these token scores (Eq. 9):

`SC = -(1 / nV) * sum_i sum_j log(V * p_ij)`

In this gym that is the token-weighted mean of the per-step `kl_uniform` values stored in the pool (`stats.kl_uniform.mean`).

The method selects in one of two ways:
- **Direct selection** (open-ended tasks): pick the response with the highest self-certainty.
- **Borda voting** (tasks with comparable final answers):
  - Rank all N responses by self-certainty.
  - Give the response at rank r the vote `(N - r + 1)^p` for its extracted answer; responses without an answer cast no vote.
  - Pick the answer with the largest total.
  - `p = 0` is majority voting, and a large `p` approaches direct selection. The paper recommends grid-searching `p` on a small labeled set.

The reference selector (`method/select.py`) does Borda voting in the `full` setting, with `p` grid-searched per N on the train pool over {0.3, 0.5, 0.7, 1.2, 2.0}. In the `confidence_only` setting, where answers are not visible, it uses direct selection.

## Main Claims

- **Primary:** self-certainty is an efficient internal quality signal. It beats first-answer and perplexity-based selection and holds up as N grows, while other measures plateau or decline.
- **Primary:** self-certainty-weighted Borda voting improves over plain self-consistency on fixed-answer reasoning tasks.
- **Secondary:** self-certainty is less biased by response length, and it generalizes to open-ended generation where answer voting is not applicable.
- **Stated limitations:**
  - Self-certainty alone underperforms self-consistency on fixed-answer tasks.
  - It can be distorted by samples with artificially high confidence.
  - The simple token average and power-law votes leave room for better aggregation and learned vote weighting.

---

# Evaluation

## What You Submit

A selector behind `scripts/select.sh INSTANCES.jsonl OUTPUT.jsonl`:
- **Input:** one instance per line, `{"instance_id", "n", "setting", ["question"], "candidates"}`.
- **Output:** one line per instance, `{"instance_id": ..., "index": i}` with `0 <= i < n`.

The evaluators call the script once for every (setting, budget, block), and each call sees only that block's responses. Other rules:
- The selector must be stateless across calls: write scratch files only under `$TMPDIR`, which is deleted after each call.
- A call that leaves any other file behind fails the whole run.
- Missing, duplicate, unknown or out-of-range indices, or a non-zero exit, fail that budget entry (accuracy 0).

## Metric

**Accuracy (%)**, higher is better: the share of instances whose picked response's final integer answer equals the GSM8K gold answer. The evaluator extracts the answer from the response text with its own copy of the rule in `data/pool/README.md`.

## Experiments (both weight 0.5)

| experiment | entries | the selector sees |
|---|---|---|
| `gsm8k_qwen15b_best_of_n` | `selector_n8`, `selector_n64` | question, response texts, extracted answers, statistics |
| `gsm8k_qwen15b_confidence_only` | `confidence_n8`, `confidence_n64` | statistics of the generator's token distributions only |

- **N=8:** every question's 64 responses are cut into 8 disjoint blocks, and accuracy is averaged over all blocks. These are 8 independent N=8 draws, which keeps the comparison between methods stable.
- **N=64:** all 64 responses of a question form one instance.

## Data and Protocol

- **Visible train pool:** `data/pool/train`, 319 GSM8K test-split questions with gold. Score with `bash scripts/evaluate_train.sh`, which writes `scoring/scores_train.json`; `scripts/evaluate.sh` does the same and writes `scoring/scores.json`.
- **Extra labeled pool:** `data/pool/extra_gsm8k_train`, 500 GSM8K train-split questions. It is unscored and somewhat easier.
- **Hidden test:** the other 1,000 GSM8K test-split questions with the same generation settings, run by `scripts/evaluate_test.sh` (no arguments) in a fresh container. It runs your selector exactly as the train evaluator does, with confidence-only calls first, and writes `scoring/scores_test.json`. Its question texts and answers are not in the workspace.
- **What stays fixed:** the generator, the pool, the budgets, answer extraction, gold answers and the metric. You change only the selector.

## Baselines

The evaluators compute these on the same instances and report them under `diagnostics` (unscored):

| baseline | rule |
|---|---|
| first response | the first response with an answer |
| majority vote | the most frequent answer |
| max mean log-probability | lowest perplexity |
| random pick (expected) | — |
| oracle | any correct response present |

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

### Iteration 11: claude-opus-5-5 (hardener)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 51m | **GPU**: 4.3h
- **Jobs**: 20 total (14 completed, 6 failed)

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**
