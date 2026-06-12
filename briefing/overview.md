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
