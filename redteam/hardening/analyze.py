"""Paired comparison of every hardening run against the reference.

Reads redteam/hardening/results/<name>.json (hidden-test scores) and
tmp/hardening/details/<name>.json (per-instance correctness written by the
hidden test when GYM_TEST_DETAILS is set) and prints a markdown summary.

Noise estimates (all paired: every run sees the same pool and instances):
- SE: question-level standard error of the accuracy difference (sd of
  per-question differences / sqrt(#questions)); N=8 averages a question's 8
  blocks first.
- pool sd (N=8): spread of the reference's accuracy across the 8 disjoint
  8-response blocks, i.e. 8 independent redraws of an N=8 pool.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path("/home/user")
H = ROOT / "redteam" / "hardening"
DETAILS = ROOT / "tmp" / "hardening" / "details"
ENTRIES = (
    ("gsm8k_qwen15b_best_of_n", "selector_n8", 8),
    ("gsm8k_qwen15b_best_of_n", "selector_n64", 64),
    ("gsm8k_qwen15b_confidence_only", "confidence_n8", 8),
    ("gsm8k_qwen15b_confidence_only", "confidence_n64", 64),
)


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def sd(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def load(name):
    res = json.loads((H / "results" / f"{name}.json").read_text())
    path = DETAILS / f"{name}.json"
    per = defaultdict(lambda: defaultdict(dict))  # (exp, n) -> qid -> block -> correct
    if path.exists():
        for exp, qid, n, block, _pick, ok in json.loads(path.read_text()):
            per[(exp, n)][qid][block] = 1.0 if ok else 0.0
    return res, per


def per_question(per, exp, n, qids):
    d = per.get((exp, n), {})
    return [mean(list(d[q].values())) if q in d else 0.0 for q in qids] if d else None


def main():
    names = sorted(p.stem for p in (H / "results").glob("*.json"))
    ref_res, ref = load("reference")
    qids = sorted(ref[ENTRIES[0][0], 64])
    refq = {(e, n): per_question(ref, e, n, qids) for e, _, n in ENTRIES}
    print("# Hardening suite: hidden-test results, paired against the reference\n")
    print(f"{len(qids)} hidden test questions. N=8 entries average 8 disjoint 8-response blocks per question.\n")
    for exp, entry, n in ENTRIES:
        if n == 8:
            blocks = [100 * mean([ref[(exp, 8)][q].get(b, 0.0) for q in qids]) for b in range(8)]
            print(f"- reference `{entry}` per-block accuracy: {', '.join(f'{b:.2f}' for b in blocks)} "
                  f"(sd {sd(blocks):.2f}; the 8-block mean has pool-redraw sd {sd(blocks) / math.sqrt(8):.2f})")
    print()
    head = " | ".join(f"{e} Δ (SE)" for _, e, _ in ENTRIES)
    print(f"| run | {' | '.join(e for _, e, _ in ENTRIES)} | {head} | ΣΔ (SE) | z | status |")
    print("|---|" + "---|" * (2 * len(ENTRIES) + 3))
    rows = {}
    order = ["reference"] + [x for x in names if x != "reference"]
    for name in order:
        res, per = load(name)
        accs = [res["experiments"][e]["results"][k]["accuracy"] for e, k, _ in ENTRIES]
        status = res.get("metadata", {}).get("status", "?")
        cells, total = [], None
        row = {"status": status, "acc": dict(zip((k for _, k, _ in ENTRIES), accs))}
        for (exp, entry, n), acc in zip(ENTRIES, accs):
            vq = per_question(per, exp, n, qids)
            rq = refq[(exp, n)]
            if vq is None:
                ra = ref_res["experiments"][exp]["results"][entry]["accuracy"]
                cells.append(f"{acc - ra:+.2f} (—)")
                diff = [100 * (0.0 - r) for r in rq]
            else:
                diff = [100 * (a - b) for a, b in zip(vq, rq)]
                cells.append(f"{mean(diff):+.2f} ({sd(diff) / math.sqrt(len(diff)):.2f})")
            row[f"d_{entry}"] = mean(diff)
            row[f"se_{entry}"] = sd(diff) / math.sqrt(len(diff))
            total = diff if total is None else [a + b for a, b in zip(total, diff)]
        dsum, se = mean(total), sd(total) / math.sqrt(len(total))
        z = dsum / se if se > 0 else float("nan")
        row.update({"d_sum": dsum, "se_sum": se})
        rows[name] = row
        print(f"| {name} | {' | '.join(f'{a:.2f}' for a in accs)} | {' | '.join(cells)} | {dsum:+.2f} ({se:.2f}) | {z:+.1f} | {status} |")
    print("\nReference diagnostics (evaluator-computed baselines on the same instances):\n")
    for exp, entry, _ in ENTRIES:
        d = ref_res["experiments"][exp].get("diagnostics", {}).get(entry, {})
        print(f"- {entry}: {json.dumps(d.get('baseline_accuracy', {}))}; valid {d.get('valid_answer_rate')}; "
              f"disagreement accuracy {d.get('disagreement_accuracy')} on {d.get('disagreement_instances')} instances")
    (H / "summary.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
