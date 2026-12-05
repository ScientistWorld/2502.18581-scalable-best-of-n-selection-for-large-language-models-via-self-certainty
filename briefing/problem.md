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
