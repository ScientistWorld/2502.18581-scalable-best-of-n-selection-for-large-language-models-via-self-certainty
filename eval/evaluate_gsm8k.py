"""Evaluate saved Best-of-N selection artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

from data.gsm8k import answers_equal


def load_rows(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def evaluate_selection(rows: list[dict[str, Any]], selection_name: str) -> dict[str, float]:
    correct = []
    valid = []
    selected_certainty = []
    selected_length = []
    for row in rows:
        selection = row["selections"][selection_name]
        prediction = selection.get("prediction")
        correct.append(1.0 if answers_equal(prediction, row["gold"]) else 0.0)
        valid.append(1.0 if prediction is not None else 0.0)
        idx = selection.get("index", 0)
        if row["candidates"]:
            candidate = row["candidates"][idx]
            selected_certainty.append(float(candidate["self_certainty"]))
            selected_length.append(float(candidate["num_tokens"]))
    return {
        "accuracy": 100.0 * mean(correct) if correct else 0.0,
        "valid_answer_rate": 100.0 * mean(valid) if valid else 0.0,
        "mean_selected_self_certainty": mean(selected_certainty) if selected_certainty else 0.0,
        "mean_selected_tokens": mean(selected_length) if selected_length else 0.0,
    }


def evaluate_artifact(path: str | Path) -> dict[str, Any]:
    rows = load_rows(path)
    if not rows:
        raise ValueError(f"No rows found in {path}")
    selection_names = sorted(rows[0]["selections"])
    scores: dict[str, Any] = {"experiments": {"gsm8k_qwen15b_best_of_n": {"results": {}}}}
    results = scores["experiments"]["gsm8k_qwen15b_best_of_n"]["results"]
    for name in selection_names:
        results[name] = evaluate_selection(rows, name)

    # Benefit/constraint summary: Borda should improve over majority voting while
    # preserving the same model and sample budget. This gap is useful for quick
    # comparisons and is computed from actual scored methods.
    for name, metrics in results.items():
        if name.startswith("borda_"):
            n_suffix = name.rsplit("_", maxsplit=1)[-1]
            baseline_name = f"self_consistency_{n_suffix}"
            if baseline_name in results:
                sc_accuracy = results[baseline_name]["accuracy"]
                metrics["accuracy_gain_vs_self_consistency"] = (
                    metrics["accuracy"] - sc_accuracy
                )
    for name, metrics in results.items():
        if name.startswith("self_certainty_"):
            n_suffix = name.rsplit("_", maxsplit=1)[-1]
            baseline_name = f"first_answer_{n_suffix}"
            if baseline_name in results:
                metrics["accuracy_gain_vs_first_answer"] = (
                    metrics["accuracy"] - results[baseline_name]["accuracy"]
                )
    return scores


def filter_to_reference(scores: dict[str, Any], reference_path: str | Path) -> None:
    """Drop scored methods that are not part of the official reference contract."""

    path = Path(reference_path)
    if not path.exists():
        return
    reference = json.loads(path.read_text())
    for exp_name, exp_scores in scores.get("experiments", {}).items():
        ref_results = (
            reference.get("experiments", {})
            .get(exp_name, {})
            .get("results", {})
        )
        if not ref_results:
            continue
        results = exp_scores.get("results", {})
        exp_scores["results"] = {
            name: metrics
            for name, metrics in results.items()
            if name in ref_results
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/self_certainty/gsm8k_qwen15b.jsonl")
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument("--reference", default="scoring/reference.json")
    parser.add_argument(
        "--include-extra",
        action="store_true",
        help="Keep selections that are not listed in reference.json.",
    )
    args = parser.parse_args()
    scores = evaluate_artifact(args.input)
    if not args.include_extra:
        filter_to_reference(scores, args.reference)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
