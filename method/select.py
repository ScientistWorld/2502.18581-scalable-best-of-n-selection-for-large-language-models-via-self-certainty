"""Reference selector: self-certainty with Borda voting (arXiv 2502.18581).

Instances come in two settings (field ``setting``):
- ``full``: question, response texts and extracted answers are visible ->
  self-certainty-weighted Borda voting (steps 1-3 below).
- ``confidence_only``: only the generator's token-distribution statistics are
  visible (no text, no answers, so no voting; the paper's open-ended setting)
  -> pick the response with the highest self-certainty (step 1 only; the
  paper's "Self-certainty" Best-of-N row).

For each instance (one question, N sampled responses):

1. Self-certainty of a response (Eq. 4 and 9): the average over its generated
   tokens of the token-wise KL(U || p(.|x, y<i)).  The gym's pool stores the
   per-step means of that per-token series together with step lengths, and
   this method aggregates them into the per-response average.
2. Borda voting (Eq. 11): rank the N responses by self-certainty
   (rank 1 = most certain) and give response r the vote (N - r + 1)^p for its
   extracted final answer.  Responses without an answer cast no vote
   (they keep their rank).  The answer with the largest total wins; ties go to
   the answer that appears first.  The returned candidate is the first
   response carrying the winning answer.
3. The power p is chosen per N by grid search on the visible train pool, as
   the paper recommends (Sec. 6.2), over the paper's values
   {0.3, 0.5, 0.7, 1.2, 2.0}; ties go to the paper's heuristic (0.3 for
   N <= 16, 1.2 for N >= 32), then to the smaller p.

Usage: python -m method.select --instances IN.jsonl --output OUT.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys

from data.pool import instances as make_instances
from data.pool import load_pool, read_jsonl

P_GRID = (0.3, 0.5, 0.7, 1.2, 2.0)


def self_certainty(candidate: dict) -> float:
    """Token-averaged KL(U || p): length-weighted mean of the per-step means."""

    steps = candidate.get("steps") or {}
    lengths = steps.get("n_tokens") or []
    means = steps.get("kl_uniform") or []
    total = sum(lengths)
    if total > 0 and len(lengths) == len(means):
        return sum(n * m for n, m in zip(lengths, means)) / total
    return float(candidate["stats"]["kl_uniform"]["mean"])


def borda_select(candidates: list[dict], power: float) -> int:
    n = len(candidates)
    certainty = [self_certainty(c) for c in candidates]
    ranked = sorted(range(n), key=lambda i: (-certainty[i], i))
    vote = {idx: float(n - rank) ** power for rank, idx in enumerate(ranked)}
    totals: dict[str, float] = {}
    first: dict[str, int] = {}
    for i, c in enumerate(candidates):
        answer = c.get("answer")
        if answer is None:
            continue
        totals[answer] = totals.get(answer, 0.0) + vote[i]
        first.setdefault(answer, i)
    if not totals:
        return 0
    winner = max(totals, key=lambda a: (totals[a], -first[a]))
    return first[winner]


def max_certainty_select(candidates: list[dict]) -> int:
    certainty = [self_certainty(c) for c in candidates]
    return max(range(len(candidates)), key=lambda i: (certainty[i], -i))


def tune_power(n: int, train_pool: list[dict]) -> float:
    default = 0.3 if n <= 16 else 1.2
    insts = make_instances(train_pool, n)
    best = None
    for p in P_GRID:
        correct = sum(inst["candidates"][borda_select(inst["candidates"], p)].get("answer") == inst["gold"] for inst in insts)
        key = (correct, p == default, -p)
        if best is None or key > best[0]:
            best = (key, p)
    return best[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instances", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    insts = read_jsonl(args.instances)
    train_pool = None
    powers: dict[int, float] = {}
    with open(args.output, "w") as out:
        for inst in insts:
            cands = inst["candidates"]
            if inst.get("setting") == "confidence_only":
                index = max_certainty_select(cands)
            else:
                n = len(cands)
                if n not in powers:
                    if train_pool is None:
                        train_pool = load_pool()
                    powers[n] = tune_power(n, train_pool)
                    print(f"[select] N={n}: Borda power p={powers[n]} (grid search on train pool)", file=sys.stderr)
                index = borda_select(cands, powers[n])
            out.write(json.dumps({"instance_id": inst["instance_id"], "index": index}) + "\n")


if __name__ == "__main__":
    main()
