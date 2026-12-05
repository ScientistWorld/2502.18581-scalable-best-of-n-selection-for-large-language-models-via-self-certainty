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
