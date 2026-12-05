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
