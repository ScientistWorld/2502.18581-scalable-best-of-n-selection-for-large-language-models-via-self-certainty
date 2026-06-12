"""GSM8K loading and answer normalization utilities for evaluation."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Iterable


ANSWER_RE = re.compile(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)")
NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")


@dataclass(frozen=True)
class GSM8KExample:
    id: str
    question: str
    answer: str
    gold: str


def normalize_number(text: str | None) -> str | None:
    if text is None:
        return None
    cleaned = text.strip().replace(",", "")
    cleaned = cleaned.rstrip(".")
    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        return None
    if value == value.to_integral_value():
        return str(int(value))
    return format(value.normalize(), "f")


def extract_gold(answer: str) -> str:
    match = ANSWER_RE.search(answer)
    if not match:
        raise ValueError(f"Could not extract GSM8K gold answer from: {answer!r}")
    gold = normalize_number(match.group(1))
    if gold is None:
        raise ValueError(f"Could not normalize GSM8K gold answer from: {answer!r}")
    return gold


def extract_prediction(text: str) -> str | None:
    """Extract the final numeric answer from free-form model output."""

    patterns = [
        r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)",
        r"(?:final answer|answer is|answer:)\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)",
    ]
    for pattern in patterns:
        matches = re.findall(pattern, text, flags=re.IGNORECASE)
        if matches:
            normalized = normalize_number(matches[-1])
            if normalized is not None:
                return normalized
    matches = NUMBER_RE.findall(text)
    if not matches:
        return None
    return normalize_number(matches[-1])


def answers_equal(prediction: str | None, gold: str) -> bool:
    return prediction is not None and normalize_number(prediction) == normalize_number(gold)


def iter_gsm8k(path: str | Path, limit: int | None = None) -> Iterable[GSM8KExample]:
    path = Path(path)
    with path.open() as handle:
        for idx, line in enumerate(handle):
            if limit is not None and idx >= limit:
                break
            row = json.loads(line)
            answer = row["answer"]
            yield GSM8KExample(
                id=f"gsm8k_test_{idx:05d}",
                question=row["question"],
                answer=answer,
                gold=extract_gold(answer),
            )


def build_cot_prompt(question: str) -> str:
    return (
        "Solve the following grade-school math problem. "
        "Reason step by step, then end with a line exactly in the form '#### <answer>'.\n\n"
        f"Question: {question}\n\n"
        "Solution:"
    )
