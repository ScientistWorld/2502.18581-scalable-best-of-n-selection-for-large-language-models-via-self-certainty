"""Read the gym's candidate pools and cut them into Best-of-N instances.

Pool layout (see ``data/pool/README.md``): ``questions.jsonl`` lists the
questions in order, ``pool-XXX.jsonl.gz`` hold one record per question with its
64 sampled candidates, ``MANIFEST.json`` records generation settings.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

TRAIN_POOL = Path(__file__).resolve().parent / "pool" / "train"


def read_jsonl(path: str | Path) -> list[dict]:
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_pool(pool_dir: str | Path = TRAIN_POOL) -> list[dict]:
    """Questions in order, each with ``candidates`` and (train only) ``gold``."""

    pool_dir = Path(pool_dir)
    questions = read_jsonl(pool_dir / "questions.jsonl")
    manifest = json.loads((pool_dir / "MANIFEST.json").read_text())
    rows: dict[str, dict] = {}
    for part in manifest["parts"]:
        for row in read_jsonl(pool_dir / part["file"]):
            rows[row["id"]] = row
    out = []
    for q in questions:
        row = rows[q["id"]]
        out.append({**q, "candidates": row["candidates"]})
    return out


def instances(pool: list[dict], n: int) -> list[dict]:
    """Disjoint size-n blocks of every question's candidates (the scoring protocol)."""

    out = []
    for q in pool:
        cands = q["candidates"]
        for block in range(len(cands) // n):
            out.append(
                {
                    "instance_id": f"{q['id']}:{n}:{block}",
                    "n": n,
                    "question": q["question"],
                    "candidates": cands[block * n : (block + 1) * n],
                    "gold": q.get("gold"),
                }
            )
    return out
