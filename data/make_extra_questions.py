"""Write the question list of the extra labeled pool (GSM8K *train* split, with gold).

``data/pool/extra_gsm8k_train`` is an unscored, labeled pool of 500 GSM8K
train-split questions that a selector may use for fitting.  It is easier for
the generator than the GSM8K test split (per-response accuracy 81% vs 71%),
so the scored train pool (``data/pool/train``) is cut from the GSM8K test
split instead (see eval/test/make_test_questions.py).

Usage: python -m data.make_extra_questions [--source data/downloads/gsm8k/train.jsonl]
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from data.gsm8k import iter_gsm8k

EXTRA_QUESTIONS = 500
SAMPLE_SEED = 2502


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/downloads/gsm8k/train.jsonl")
    parser.add_argument("--out", default="data/pool/extra_gsm8k_train/questions.jsonl")
    args = parser.parse_args()
    examples = list(iter_gsm8k(args.source, prefix="gsm8k_train"))
    picked = sorted(random.Random(SAMPLE_SEED).sample(range(len(examples)), EXTRA_QUESTIONS))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as handle:
        for idx in picked:
            ex = examples[idx]
            handle.write(json.dumps({"id": ex.id, "question": ex.question, "gold": ex.gold}) + "\n")
    print(f"wrote {len(picked)} questions to {out}")


if __name__ == "__main__":
    main()
