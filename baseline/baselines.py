"""Simple same-pool selectors, runnable through the selector interface.

  first_answer      first response that has an extractable answer
  majority_vote     most frequent answer (self-consistency); ties -> first seen
  max_mean_logprob  response with the highest mean token log-probability
                    (lowest perplexity) among those with an answer

Usage: python -m baseline.baselines --kind majority_vote --instances IN --output OUT
(``scripts/baseline.sh <kind> IN OUT`` wraps this.)
"""

from __future__ import annotations

import argparse
import json

from data.pool import read_jsonl


def first_answer(cands: list[dict]) -> int:
    return next((i for i, c in enumerate(cands) if c.get("answer") is not None), 0)


def majority_vote(cands: list[dict]) -> int:
    counts: dict[str, int] = {}
    first: dict[str, int] = {}
    for i, c in enumerate(cands):
        a = c.get("answer")
        if a is None:
            continue
        counts[a] = counts.get(a, 0) + 1
        first.setdefault(a, i)
    if not counts:
        return 0
    return first[max(counts, key=lambda a: (counts[a], -first[a]))]


def max_mean_logprob(cands: list[dict]) -> int:
    scored = [(c["stats"]["logprob"]["mean"], -i) for i, c in enumerate(cands) if c.get("answer") is not None]
    return -max(scored)[1] if scored else 0


KINDS = {"first_answer": first_answer, "majority_vote": majority_vote, "max_mean_logprob": max_mean_logprob}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=sorted(KINDS), required=True)
    parser.add_argument("--instances", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    pick = KINDS[args.kind]
    with open(args.output, "w") as out:
        for inst in read_jsonl(args.instances):
            out.write(json.dumps({"instance_id": inst["instance_id"], "index": pick(inst["candidates"])}) + "\n")


if __name__ == "__main__":
    main()
