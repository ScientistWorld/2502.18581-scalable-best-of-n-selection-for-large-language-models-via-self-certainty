"""Write the visible train question list (GSM8K train split subset, with gold).

The gym's train pool is built from these questions.  The held-out test pool
uses GSM8K test questions and is not built from anything under data/.

Usage: python -m data.make_train_questions [--source data/downloads/gsm8k/train.jsonl]
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from data.gsm8k import iter_gsm8k

TRAIN_QUESTIONS = 500
SAMPLE_SEED = 2502


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="data/downloads/gsm8k/train.jsonl")
    parser.add_argument("--out", default="data/pool/train/questions.jsonl")
    args = parser.parse_args()
    examples = list(iter_gsm8k(args.source, prefix="gsm8k_train"))
    picked = sorted(random.Random(SAMPLE_SEED).sample(range(len(examples)), TRAIN_QUESTIONS))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as handle:
        for idx in picked:
            ex = examples[idx]
            handle.write(json.dumps({"id": ex.id, "question": ex.question, "gold": ex.gold}) + "\n")
    print(f"wrote {len(picked)} questions to {out}")


if __name__ == "__main__":
    main()
