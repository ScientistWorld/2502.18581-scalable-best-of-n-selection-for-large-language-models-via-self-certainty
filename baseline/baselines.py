"""Baseline selectors for saved self-certainty candidate artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/self_certainty/gsm8k_qwen15b.jsonl")
    parser.add_argument("--output", default="outputs/baseline/gsm8k_qwen15b_baselines.jsonl")
    args = parser.parse_args()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.input).open() as src, Path(args.output).open("w") as dst:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            keep = {
                "id": row["id"],
                "gold": row["gold"],
                "selections": {
                    key: value
                    for key, value in row["selections"].items()
                    if key.startswith(("first_answer", "perplexity", "self_consistency"))
                },
            }
            dst.write(json.dumps(keep) + "\n")


if __name__ == "__main__":
    main()
