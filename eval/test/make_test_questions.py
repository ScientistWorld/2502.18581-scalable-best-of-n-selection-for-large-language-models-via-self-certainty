"""Split the GSM8K test split into the visible train pool and the hidden test pool.

Run once by the gym from the raw GSM8K test file (public source:
https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl).
The raw file is never stored in the workspace.

- 319 questions (fixed random sample) -> data/pool/train/questions.jsonl, with gold
  (the visible train pool; same distribution as the hidden test).
- the other 1,000 -> eval/test/pool/questions.jsonl (no gold) and
  eval/test/gold.bin (sealed gold answers).

Usage: python -m eval.test.make_test_questions --source /path/to/gsm8k/test.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from eval.test.evaluate import GOLD_PATH, POOL_DIR, ROOT, normalize_number, seal

TRAIN_QUESTIONS = 319
SPLIT_SEED = 2502


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    rows = []
    with Path(args.source).open() as handle:
        for idx, line in enumerate(handle):
            row = json.loads(line)
            match = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", row["answer"])
            rows.append({"id": f"gsm8k_test_{idx:05d}", "question": row["question"], "gold": normalize_number(match.group(1))})
    train_idx = set(random.Random(SPLIT_SEED).sample(range(len(rows)), TRAIN_QUESTIONS))
    train = [r for i, r in enumerate(rows) if i in train_idx]
    test = [r for i, r in enumerate(rows) if i not in train_idx]
    train_path = ROOT / "data" / "pool" / "train" / "questions.jsonl"
    train_path.parent.mkdir(parents=True, exist_ok=True)
    with train_path.open("w") as handle:
        for r in train:
            handle.write(json.dumps(r) + "\n")
    POOL_DIR.mkdir(parents=True, exist_ok=True)
    with (POOL_DIR / "questions.jsonl").open("w") as handle:
        for r in test:
            handle.write(json.dumps({"id": r["id"], "question": r["question"]}) + "\n")
    GOLD_PATH.write_bytes(seal({r["id"]: r["gold"] for r in test}))
    print(f"wrote {len(train)} train questions and {len(test)} hidden test questions (sealed gold)")


if __name__ == "__main__":
    main()
