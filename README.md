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

The paper reports GSM8K `N=8` accuracy for first valid answer, perplexity-based selection, self-consistency, direct confidence selection, and confidence-weighted voting. These values are recorded in `scoring/reference.json`.

## Evaluation Protocol

Use the GSM8K test split. Generate a fixed pool of `N=8` sampled chain-of-thought responses per question with temperature `0.6` and top-p `0.9`, then evaluate all selectors on that same pool. The evaluator reads saved candidate artifacts and selected outputs; it must not regenerate model responses or import code from `method/`.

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


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
