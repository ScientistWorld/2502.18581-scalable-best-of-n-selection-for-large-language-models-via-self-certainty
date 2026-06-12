# Research Direction

## Research Problem
This benchmark studies reward-free selection from multiple LLM candidate responses. The goal is to improve answer quality using information available from the generator and the sampled responses, without training or running a separate verifier or reward model.

## Core Contribution
The paper's contribution is a distribution-aware confidence signal for generated responses and its use in Best-of-N selection. Future work should stay within candidate selection, confidence estimation, and same-pool voting/ranking methods.

## Approach Scope
Scientists may change how confidence is aggregated across tokens, how candidate ranks are converted into votes, how invalid answers are handled, or how same-answer groups are scored. They may use logits, probabilities, generated text, extracted answers, and metadata saved in the candidate artifact.

## Out of Bounds
- Training a separate verifier, reward model, or answer classifier.
- Replacing the generator with a larger model or an ensemble.
- Increasing the number of generated candidates for the scored experiment.
- Using external tools, calculators, symbolic solvers, or retrieval to solve GSM8K directly.
- Changing the task from same-pool response selection to answer generation.
