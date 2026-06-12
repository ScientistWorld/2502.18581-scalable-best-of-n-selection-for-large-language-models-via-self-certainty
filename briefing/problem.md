# Problem Definition

## Research Question

How can an LLM choose the best answer from multiple sampled responses at test time without training or running an external reward model?

## Why It Matters

Best-of-N sampling can improve reasoning accuracy, but expensive reward models and answer-only voting are not always practical. A good selector should improve accuracy over a single sampled answer, scale with more candidates, and remain usable on fixed-answer reasoning tasks where final answers can be checked.

## Success Criteria

A successful system generates multiple candidate responses for each problem, selects one candidate under a fixed sample budget, and achieves higher answer accuracy than simple baselines such as the first valid sampled answer, average log-probability/perplexity selection, and majority voting. It should report invalid-answer rate and use the same generated candidate pool for every selector.
