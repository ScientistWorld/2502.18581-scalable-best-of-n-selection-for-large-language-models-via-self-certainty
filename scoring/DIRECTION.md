# Research Direction

## Research Problem
Reward-free Best-of-N selection: choose the best of N responses sampled from a language model, using only signals from the generator itself and from the sampled responses. No trained external verifier, no tools, no extra sampling.

## Core Contribution
The paper's contribution is a distribution-aware confidence signal for a generated response, read from the generator's full next-token distributions, and its use in Best-of-N selection. On its own the signal ranks responses; for tasks with comparable answers it is combined with answer voting.

## Approach Scope
In scope:
- New ways to measure confidence from the provided per-token statistics.
- New ways to aggregate across tokens or reasoning steps: averages, tails, minima, position or step weighting.
- Combining several statistics.
- Turning confidence ranks or scores into votes.
- Handling responses without an answer.
- Learning such aggregation or vote-weighting functions from the visible labeled pools. Small models over the provided statistics and answer-cluster features are allowed; the paper names data-driven vote weighting as future work.
- Using the response text in the full setting (for example consistency between responses).

## Out of Bounds
- Reward models, verifier or judge language models, calculators, symbolic solvers, retrieval, or any external tool.
- Generating new responses or re-running the generator.
- Using other blocks of the same question, state carried between selector calls, or anything under `eval/`, the repository history, or GSM8K test answers.
- Changing the pools, answer extraction, budgets or evaluators.
