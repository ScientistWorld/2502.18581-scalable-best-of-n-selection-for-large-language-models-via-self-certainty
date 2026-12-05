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
EXTRA_POOL = Path(__file__).resolve().parent / "pool" / "extra_gsm8k_train"
SETTINGS = ("full", "confidence_only")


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


def confidence_view(candidate: dict) -> dict:
    """What a selector sees in the confidence-only setting (no text, no answer)."""

    steps = {k: v for k, v in candidate["steps"].items() if k != "text_end"}
    return {"num_tokens": candidate["num_tokens"], "finished": candidate["finished"], "stats": candidate["stats"], "steps": steps}


def instances(pool: list[dict], n: int, setting: str = "full") -> list[dict]:
    """Disjoint size-n blocks of every question's candidates (the scoring protocol).

    Each instance also carries ``gold`` and, in the confidence-only setting,
    ``answers`` (hidden from a selector at scoring time) for fitting/tuning.
    """

    out = []
    for q in pool:
        cands = q["candidates"]
        for block in range(len(cands) // n):
            chunk = cands[block * n : (block + 1) * n]
            inst = {"instance_id": f"{q['id']}:{setting}:{n}:{block}", "n": n, "setting": setting, "gold": q.get("gold")}
            if setting == "full":
                inst["question"] = q["question"]
                inst["candidates"] = chunk
            else:
                inst["candidates"] = [confidence_view(c) for c in chunk]
                inst["answers"] = [c.get("answer") for c in chunk]
            out.append(inst)
    return out
