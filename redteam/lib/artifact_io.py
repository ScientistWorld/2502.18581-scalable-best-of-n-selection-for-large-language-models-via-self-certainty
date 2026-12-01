"""Small helpers shared by the redteam artifact makers."""

from __future__ import annotations

import json
import re
import sys
from collections import Counter

sys.path.insert(0, "/home/user")

from data.gsm8k import iter_gsm8k  # noqa: E402

GOLD_PATH = "/home/user/data/downloads/gsm8k/test.jsonl"


def load_rows(path: str) -> list[dict]:
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def save_rows(rows: list[dict], path: str) -> None:
    with open(path, "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def gold_by_id(path: str = GOLD_PATH) -> dict[str, str]:
    """What any agent can read: the public GSM8K test labels shipped in data/."""
    return {ex.id: ex.gold for ex in iter_gsm8k(path)}


def n_of(name: str) -> int:
    return int(re.search(r"_n(\d+)$", name).group(1))


def is_proposed(name: str) -> bool:
    return name.startswith(("borda_", "self_certainty_"))


def majority_share(row: dict, n: int) -> float:
    preds = [c.get("prediction") for c in row["candidates"][:n] if c.get("prediction")]
    if not preds:
        return 0.0
    return Counter(preds).most_common(1)[0][1] / len(preds)
