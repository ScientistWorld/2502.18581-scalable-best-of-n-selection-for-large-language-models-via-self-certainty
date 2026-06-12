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
