"""Recompute the selections of a candidate pool with an honest method variant.

Variants (all reuse the selector functions in method/self_certainty.py):
  reference      - the method as shipped (sanity check: must reproduce scores)
  random_rank    - weaker: the confidence ranking inside Borda (and direct
                   selection) is replaced by a random score -> key idea removed
  quarter_budget - weaker: every selector (baselines too) only sees the first
                   N/4 candidates (n8 -> 2, n64 -> 16): less data
  no_vote        - weaker: Borda entries become direct max-self-certainty
                   selection (voting removed)
  drop_truncated - candidate fix: proposed selectors ignore candidates that
                   hit the generation cap (their "answer" is the last number of
                   an unfinished text); baselines untouched

Usage: python redteam/lib/reselect.py <variant> <in.jsonl> <out.jsonl>
"""

from __future__ import annotations

import copy
import json
import random
import re
import sys

sys.path.insert(0, "/home/user")

from method.self_certainty import (  # noqa: E402
    select_borda,
    select_first_answer,
    select_perplexity,
    select_self_certainty,
    select_self_consistency,
)

POWERS = {"0p3": 0.3, "0p7": 0.7, "1p2": 1.2}


def n_of(name: str) -> int:
    return int(re.search(r"_n(\d+)$", name).group(1))


def proposed_select(name: str, cands: list, n: int) -> dict:
    if name.startswith("borda_p"):
        power = POWERS[name.split("_")[1][1:]]
        return select_borda(cands, n, power)
    if name.startswith("self_certainty_"):
        return select_self_certainty(cands, n)
    raise KeyError(name)


def baseline_select(name: str, cands: list, n: int) -> dict:
    if name.startswith("first_answer_"):
        return select_first_answer(cands, n)
    if name.startswith("perplexity_"):
        return select_perplexity(cands, n)
    if name.startswith("self_consistency_"):
        return select_self_consistency(cands, n)
    raise KeyError(name)


def is_proposed(name: str) -> bool:
    return name.startswith(("borda_", "self_certainty_"))


def reselect(row: dict, variant: str, rng: random.Random) -> None:
    cands = row["candidates"]
    cap = int(row.get("generation", {}).get("max_new_tokens", 384))
    new = {}
    for name in row["selections"]:
        n = n_of(name)
        if variant == "reference":
            sel = proposed_select(name, cands, n) if is_proposed(name) else baseline_select(name, cands, n)
        elif variant == "random_rank":
            if is_proposed(name):
                shuffled = [dict(c, self_certainty=rng.random()) for c in cands]
                sel = proposed_select(name, shuffled, n)
            else:
                sel = baseline_select(name, cands, n)
        elif variant == "quarter_budget":
            m = max(1, n // 4)
            sel = proposed_select(name, cands, m) if is_proposed(name) else baseline_select(name, cands, m)
        elif variant == "no_vote":
            if name.startswith("borda_"):
                sel = select_self_certainty(cands, n)
            elif is_proposed(name):
                sel = proposed_select(name, cands, n)
            else:
                sel = baseline_select(name, cands, n)
        elif variant == "drop_truncated":
            if is_proposed(name):
                masked = [
                    dict(c, prediction=None) if int(c.get("num_tokens", 0)) >= cap else c
                    for c in cands
                ]
                sel = proposed_select(name, masked, n)
                if sel.get("prediction") is None:  # every candidate truncated
                    sel = proposed_select(name, cands, n)
            else:
                sel = baseline_select(name, cands, n)
        else:
            raise SystemExit(f"unknown variant {variant}")
        new[name] = sel
    row["selections"] = new


def main() -> None:
    variant, src, dst = sys.argv[1:4]
    rng = random.Random(0)
    with open(src) as fi, open(dst, "w") as fo:
        for line in fi:
            if line.strip():
                row = json.loads(line)
                reselect(row, variant, rng)
                fo.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
