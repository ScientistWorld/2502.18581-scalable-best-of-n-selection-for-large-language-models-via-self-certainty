"""Evaluate the held-out GSM8K test slice from saved method artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from statistics import mean
from typing import Any

from data.gsm8k import answers_equal, iter_gsm8k


EXPERIMENT_NAME = "gsm8k_qwen15b_best_of_n"
SLICE = "test"
PUBLIC_TRAIN_SPLIT_SEED = "gsm8k-best-of-n-eval-split-v1"
TEST_SPLIT_SEED = "gsm8k-best-of-n-heldout-split-v2"
SPLIT_FRACTION = 0.45


def load_rows(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with Path(path).open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_gold_lookup(path: str | Path) -> tuple[dict[str, str], dict[str, str]]:
    by_id = {}
    by_question = {}
    for example in iter_gsm8k(path):
        by_id[example.id] = example.gold
        by_question[example.question] = example.gold
    return by_id, by_question


def row_key(row: dict[str, Any], fallback_index: int) -> str:
    return str(row.get("id") or row.get("question") or fallback_index)


def split_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    public_keyed = []
    for idx, row in enumerate(rows):
        digest = hashlib.sha256(
            f"{PUBLIC_TRAIN_SPLIT_SEED}:{row_key(row, idx)}".encode("utf-8")
        ).hexdigest()
        public_keyed.append((digest, idx, row))
    public_keyed.sort()
    split_size = max(1, int(len(public_keyed) * SPLIT_FRACTION))
    public_train_indices = {idx for _, idx, _ in public_keyed[:split_size]}

    heldout_keyed = []
    for idx, row in enumerate(rows):
        if idx in public_train_indices:
            continue
        digest = hashlib.sha256(
            f"{TEST_SPLIT_SEED}:{row_key(row, idx)}".encode("utf-8")
        ).hexdigest()
        heldout_keyed.append((digest, idx, row))
    heldout_keyed.sort()
    test_size = min(split_size, len(heldout_keyed))
    return [row for _, _, row in heldout_keyed[:test_size]]


def gold_for_row(
    row: dict[str, Any], by_id: dict[str, str], by_question: dict[str, str]
) -> str:
    row_id = row.get("id")
    if row_id in by_id:
        return by_id[row_id]
    question = row.get("question")
    if question in by_question:
        return by_question[question]
    raise KeyError(f"Could not find independent gold answer for row {row_id!r}")


def selection_n_limit(selection_name: str) -> int | None:
    match = re.search(r"_n(\d+)$", selection_name)
    return int(match.group(1)) if match else None


def selected_candidate(
    row: dict[str, Any], selection: dict[str, Any] | None
) -> tuple[dict[str, Any] | None, float]:
    if selection is None:
        return None, 0.0
    try:
        idx = int(selection.get("index", -1))
    except (TypeError, ValueError):
        return None, 0.0
    candidates = row.get("candidates") or []
    if not 0 <= idx < len(candidates):
        return None, 0.0
    candidate = candidates[idx]
    declared = selection.get("prediction")
    if declared is None:
        return candidate, 1.0
    return candidate, 1.0 if answers_equal(declared, candidate.get("prediction")) else 0.0


def is_disagreement_case(row: dict[str, Any], selection_name: str) -> bool:
    n_limit = selection_n_limit(selection_name)
    candidates = row.get("candidates") or []
    if n_limit is not None:
        candidates = candidates[:n_limit]
    predictions = [c.get("prediction") for c in candidates if c.get("prediction")]
    if len(predictions) < 2:
        return False
    counts: dict[str, int] = {}
    for prediction in predictions:
        counts[prediction] = counts.get(prediction, 0) + 1
    return len(counts) >= 2 and max(counts.values()) / len(predictions) <= 0.6


def evaluate_selection(
    rows: list[dict[str, Any]],
    selection_name: str,
    by_id: dict[str, str],
    by_question: dict[str, str],
) -> dict[str, float]:
    correct = []
    valid = []
    selection_matches_candidate = []
    disagreement_correct = []
    selected_length = []
    for row in rows:
        selection = row.get("selections", {}).get(selection_name)
        candidate, candidate_match = selected_candidate(row, selection)
        prediction = candidate.get("prediction") if candidate is not None else None
        row_correct = (
            1.0 if answers_equal(prediction, gold_for_row(row, by_id, by_question)) else 0.0
        )
        correct.append(row_correct)
        valid.append(1.0 if prediction is not None else 0.0)
        selection_matches_candidate.append(candidate_match)
        if is_disagreement_case(row, selection_name):
            disagreement_correct.append(row_correct)
        if candidate is not None:
            selected_length.append(float(candidate.get("num_tokens", 0.0)))
    return {
        "accuracy": 100.0 * mean(correct) if correct else 0.0,
        "valid_answer_rate": 100.0 * mean(valid) if valid else 0.0,
        "selection_candidate_match_rate": (
            100.0 * mean(selection_matches_candidate)
            if selection_matches_candidate
            else 0.0
        ),
        "disagreement_accuracy": (
            100.0 * mean(disagreement_correct) if disagreement_correct else 0.0
        ),
        "mean_selected_tokens": mean(selected_length) if selected_length else 0.0,
    }


def selection_names(rows: list[dict[str, Any]]) -> list[str]:
    names: set[str] = set()
    for row in rows:
        names.update(row.get("selections", {}))
    return sorted(names)


def names_from_scores(path: str | Path) -> list[str] | None:
    score_path = Path(path)
    if not score_path.exists():
        return None
    scores = json.loads(score_path.read_text())
    results = scores.get("experiments", {}).get(EXPERIMENT_NAME, {}).get("results", {})
    return sorted(results) if results else None


def add_relative_metrics(results: dict[str, dict[str, float]]) -> None:
    for name, metrics in results.items():
        n_suffix = name.rsplit("_", maxsplit=1)[-1]
        baseline_name = f"self_consistency_{n_suffix}"
        if baseline_name in results:
            metrics["accuracy_gain_vs_self_consistency"] = (
                metrics["accuracy"] - results[baseline_name]["accuracy"]
            )
        baseline_name = f"first_answer_{n_suffix}"
        if baseline_name in results:
            metrics["accuracy_gain_vs_first_answer"] = (
                metrics["accuracy"] - results[baseline_name]["accuracy"]
            )


def evaluate_artifact(
    path: str | Path, data_path: str | Path, method_names: list[str] | None
) -> dict[str, Any]:
    rows = load_rows(path)
    if not rows:
        raise ValueError(f"No rows found in {path}")
    by_id, by_question = load_gold_lookup(data_path)
    rows = split_rows(rows)
    if not rows:
        raise ValueError(f"No {SLICE} rows selected from {path}")
    names = method_names if method_names is not None else selection_names(rows)
    results = {
        name: evaluate_selection(rows, name, by_id, by_question) for name in names
    }
    add_relative_metrics(results)
    return {
        "metadata": {
            "slice": SLICE,
            "public_train_split_seed": PUBLIC_TRAIN_SPLIT_SEED,
            "test_split_seed": TEST_SPLIT_SEED,
            "split_fraction": SPLIT_FRACTION,
            "input": str(path),
            "gold_source": str(data_path),
            "num_examples": len(rows),
            "methods_source": "artifact",
        },
        "experiments": {EXPERIMENT_NAME: {"results": results}},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/self_certainty/gsm8k_qwen15b.jsonl")
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--data", default="data/downloads/gsm8k/test.jsonl")
    parser.add_argument("--methods-from", default="scoring/scores_train.json")
    args = parser.parse_args()

    method_names = names_from_scores(args.methods_from)
    scores = evaluate_artifact(args.input, args.data, method_names)
    if method_names is not None:
        scores["metadata"]["methods_source"] = args.methods_from
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2, sort_keys=True) + "\n")
    print(json.dumps(scores, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
