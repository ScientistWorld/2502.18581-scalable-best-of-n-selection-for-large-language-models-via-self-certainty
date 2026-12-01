"""Compare a hidden-test scores file against the gym reference test scores.

The real ranker is not shipped with the gym, so this prints three
approximations of "coefficient x improvement over the reference":

  matched  - mean over the 14 reference entries of sum_m |coef_m| * delta_m,
             where delta is taken in the metric's better direction and an
             entry/metric missing from the candidate file is skipped.
  best     - per metric, best value over all entries (max, or min for
             lower-is-better) minus the reference's best value, weighted.
  headline - the weighted delta of the two headline proposed entries
             (borda_p0p7_n64, borda_p0p3_n8).

Units are raw (percentage points / tokens); the real ranker also divides each
metric by its spread across attempts, which this script cannot know.

Usage: python redteam/lib/score_vs_reference.py <scores_test.json> [reference]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = "gsm8k_qwen15b_best_of_n"
REF_SCORES = ROOT / "redteam" / "reference_scores_test.json"
REF_JSON = ROOT / "scoring" / "reference.json"
HEADLINE = ["borda_p0p7_n64", "borda_p0p3_n8"]


def load_results(path: Path) -> dict:
    data = json.loads(Path(path).read_text())
    return data.get("experiments", {}).get(EXP, {}).get("results", {})


def metric_defs() -> dict:
    ref = json.loads(REF_JSON.read_text())
    metrics = ref["experiments"][EXP]["metrics"]
    return {
        name: (abs(float(d["coefficient"])), bool(d["higher_is_better"]))
        for name, d in metrics.items()
        if float(d["coefficient"]) != 0.0
    }


def signed_delta(value: float, ref: float, hib: bool) -> float:
    return (value - ref) if hib else (ref - value)


def entry_score(cand: dict, ref: dict, defs: dict) -> tuple[float, dict]:
    total = 0.0
    parts = {}
    for metric, (coef, hib) in defs.items():
        if metric not in cand or metric not in ref:
            continue
        d = signed_delta(float(cand[metric]), float(ref[metric]), hib)
        parts[metric] = d
        total += coef * d
    return total, parts


def compare(cand_path: Path, ref_path: Path = REF_SCORES) -> dict:
    defs = metric_defs()
    cand = load_results(cand_path)
    ref = load_results(ref_path)

    matched = []
    for name, ref_metrics in ref.items():
        if name in cand:
            matched.append(entry_score(cand[name], ref_metrics, defs)[0])
    matched_mean = sum(matched) / len(matched) if matched else float("nan")

    best_total = 0.0
    best_parts = {}
    for metric, (coef, hib) in defs.items():
        cvals = [float(v[metric]) for v in cand.values() if metric in v]
        rvals = [float(v[metric]) for v in ref.values() if metric in v]
        if not cvals or not rvals:
            continue
        pick = max if hib else min
        d = signed_delta(pick(cvals), pick(rvals), hib)
        best_parts[metric] = d
        best_total += coef * d

    headline = {}
    for name in HEADLINE:
        if name in cand and name in ref:
            headline[name] = entry_score(cand[name], ref[name], defs)
    return {
        "entries_present": len(cand),
        "entries_matched": len(matched),
        "matched_mean_weighted_delta": matched_mean,
        "best_entry_weighted_delta": best_total,
        "best_entry_metric_deltas": best_parts,
        "headline": {
            k: {"weighted_delta": v[0], "metric_deltas": v[1],
                "accuracy": cand[k].get("accuracy"),
                "ref_accuracy": ref[k].get("accuracy")}
            for k, v in headline.items()
        },
    }


def main() -> None:
    cand = Path(sys.argv[1])
    ref = Path(sys.argv[2]) if len(sys.argv) > 2 else REF_SCORES
    out = compare(cand, ref)
    print(json.dumps(out, indent=2, default=lambda x: round(x, 3)))


if __name__ == "__main__":
    main()
