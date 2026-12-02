"""Write the held-out test question list and its sealed gold answers.

Run once by the gym from a raw GSM8K test file (public source:
https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl).
The raw file is never stored in the workspace.

Usage: python -m eval.test.make_test_questions --source /path/to/gsm8k/test.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from eval.test.evaluate import GOLD_PATH, POOL_DIR, normalize_number, seal


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    questions, gold = [], {}
    with Path(args.source).open() as handle:
        for idx, line in enumerate(handle):
            row = json.loads(line)
            qid = f"gsm8k_test_{idx:05d}"
            match = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", row["answer"])
            gold[qid] = normalize_number(match.group(1))
            questions.append({"id": qid, "question": row["question"]})
    POOL_DIR.mkdir(parents=True, exist_ok=True)
    with (POOL_DIR / "questions.jsonl").open("w") as handle:
        for q in questions:
            handle.write(json.dumps(q) + "\n")
    GOLD_PATH.write_bytes(seal(gold))
    print(f"wrote {len(questions)} test questions and sealed gold")


if __name__ == "__main__":
    main()
