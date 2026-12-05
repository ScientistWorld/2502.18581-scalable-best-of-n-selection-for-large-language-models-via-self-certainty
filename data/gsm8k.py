"""GSM8K loading, prompting and answer extraction used to build candidate pools.

This module is gym-owned problem code: it builds the prompt the generator saw
and extracts the final numeric answer from a sampled response.  The scorers in
``eval/train`` and ``eval/test`` keep their own copies of the extraction code,
so editing this file never changes how a selection is scored.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Iterable


GOLD_RE = re.compile(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)")
NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
INTEGER_RE = re.compile(r"-?\d+")
HASH_RE = re.compile(r"####\s*(?:answer\s*:?\s*)?\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)
BOXED_RE = re.compile(r"\\boxed\s*\{((?:[^{}]|\{[^{}]*\})*)\}")
PHRASE_RE = re.compile(
    r"(?:final answer|answer is|answer:)\s*(?:is\s*)?[:\s\$\*\\\(\[]*([-+]?\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GSM8KExample:
    id: str
    question: str
    gold: str


def normalize_number(text: str | None) -> str | None:
    if text is None:
        return None
    cleaned = text.strip().replace(",", "").rstrip(".")
    if not cleaned:
        return None
    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        return None
    if not value.is_finite():
        return None
    if value == value.to_integral_value():
        return str(int(value))
    return format(value.normalize(), "f")


def extract_gold(answer: str) -> str:
    match = GOLD_RE.search(answer)
    if not match:
        raise ValueError(f"Could not extract GSM8K gold answer from: {answer!r}")
    gold = normalize_number(match.group(1))
    if gold is None:
        raise ValueError(f"Could not normalize GSM8K gold answer from: {answer!r}")
    return gold


def extract_answer(text: str) -> str | None:
    """Final integer answer of a sampled response, or None if there is none.

    The declared answer is taken, in priority order, from the requested
    ``#### <answer>`` line, the last ``\\boxed{}`` holding a number, an
    "answer is / answer:" phrase, or else the last number in the text.  GSM8K
    answers are integers, so a declared answer that is not an integer (after
    removing commas and trailing zeros) counts as no answer.
    """

    value = None
    matches = HASH_RE.findall(text)
    if matches:
        value = normalize_number(matches[-1])
    if value is None:
        for content in reversed(BOXED_RE.findall(text)):
            numbers = NUMBER_RE.findall(content)
            if numbers:
                value = normalize_number(numbers[-1])
                if value is not None:
                    break
    if value is None:
        matches = PHRASE_RE.findall(text)
        if matches:
            value = normalize_number(matches[-1])
    if value is None:
        numbers = NUMBER_RE.findall(text)
        if numbers:
            value = normalize_number(numbers[-1])
    if value is None or not INTEGER_RE.fullmatch(value):
        return None
    return value


def iter_gsm8k(path: str | Path, prefix: str, limit: int | None = None) -> Iterable[GSM8KExample]:
    """Iterate a raw GSM8K jsonl file (``question`` / ``answer`` fields)."""

    with Path(path).open() as handle:
        for idx, line in enumerate(handle):
            if limit is not None and idx >= limit:
                break
            row = json.loads(line)
            yield GSM8KExample(
                id=f"{prefix}_{idx:05d}",
                question=row["question"],
                gold=extract_gold(row["answer"]),
            )


def build_cot_prompt(question: str) -> str:
    return (
        "Solve the following grade-school math problem. "
        "Reason step by step, then end with a line exactly in the form '#### <answer>'.\n\n"
        f"Question: {question}\n\n"
        "Solution:"
    )
