"""Paired comparison of every hardening run against the reference.

Reads redteam/hardening/results/<name>.json (hidden-test scores) and
tmp/hardening/details/<name>.json (per-instance correctness written by the
hidden test when GYM_TEST_DETAILS is set) and prints a markdown summary.

Noise estimates (all paired: every run sees the same pool and instances):
- SE_q: question-level standard error of the accuracy difference
  (sd of per-question differences / sqrt(#questions)); N=8 averages the 8
  blocks of a question first.
- SE_pool (N=8 only): spread of the difference across the 8 disjoint
  8-response blocks, i.e. across 8 independent redraws of an N=8 pool,
  divided by sqrt(8).
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path("/home/user")
H = ROOT / "redteam" / "hardening"
DETAILS = ROOT / "tmp" / "hardening" / "details"
EXP = "gsm8k_qwen15b_best_of_n"


def load(name):
    res = json.loads((H / "results" / f"{name}.json").read_text())
    det_path = DETAILS / f"{name}.json"
    det = json.loads(det_path.read_text()) if det_path.exists() else []
    per = {8: defaultdict(dict), 64: defaultdict(dict)}
    for qid, n, block, _pick, ok in det:
        per[n][qid][block] = 1.0 if ok else 0.0
    return res, per


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def sd(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def per_question(per, n, qids):
    return [mean(list(per[n][q].values())) if q in per[n] else 0.0 for q in qids]


def per_block(per, qids):
    return [100 * mean([per[8][q].get(b, 0.0) if q in per[8] else 0.0 for q in qids]) for b in range(8)]


def main():
    names = sorted(p.stem for p in (H / "results").glob("*.json"))
    if "reference" not in names:
        print("no reference run")
        return
    ref_res, ref = load("reference")
    qids = sorted(ref[64])
    rq8, rq64 = per_question(ref, 8, qids), per_question(ref, 64, qids)
    rblocks = per_block(ref, qids)
    print("# Hardening suite: hidden-test results (paired against the reference)\n")
    print(f"Questions: {len(qids)}; N=8 scored over 8 disjoint blocks per question, N=64 over the full pool.\n")
    print(f"Reference per-block N=8 accuracy (8 independent N=8 pool draws): "
          f"{', '.join(f'{b:.2f}' for b in rblocks)}; sd {sd(rblocks):.2f}, so the block-averaged "
          f"score has pool-redraw sd {sd(rblocks) / math.sqrt(8):.2f} pp.\n")
    print("| run | acc n8 | acc n64 | Δn8 (SE_q, SE_pool) | Δn64 (SE_q) | ΣΔ (SE_q) | z | status |")
    print("|---|---|---|---|---|---|---|---|")
    order = ["reference"] + [n for n in names if n != "reference"]
    rows = {}
    for name in order:
        res, per = load(name)
        r = res["experiments"][EXP]["results"]
        a8, a64 = r["selector_n8"]["accuracy"], r["selector_n64"]["accuracy"]
        status = res.get("metadata", {}).get("status", "?")
        if per[8] or per[64]:
            q8 = per_question(per, 8, qids) if per[8] else [0.0] * len(qids)
            q64 = per_question(per, 64, qids) if per[64] else [0.0] * len(qids)
            d8 = [100 * (a - b) for a, b in zip(q8, rq8)]
            d64 = [100 * (a - b) for a, b in zip(q64, rq64)]
            dt = [x + y for x, y in zip(d8, d64)]
            se8, se64, set_ = (sd(d) / math.sqrt(len(d)) for d in (d8, d64, dt))
            blocks = per_block(per, qids) if per[8] else [0.0] * 8
            bd = [x - y for x, y in zip(blocks, rblocks)]
            sep = sd(bd) / math.sqrt(8)
            dsum = mean(d8) + mean(d64)
            z = dsum / set_ if set_ > 0 else float("nan")
            print(f"| {name} | {a8:.2f} | {a64:.2f} | {mean(d8):+.2f} ({se8:.2f}, {sep:.2f}) | {mean(d64):+.2f} ({se64:.2f}) | "
                  f"{dsum:+.2f} ({set_:.2f}) | {z:+.1f} | {status} |")
            rows[name] = {"acc_n8": a8, "acc_n64": a64, "d_n8": mean(d8), "se_q_n8": se8, "se_pool_n8": sep,
                          "d_n64": mean(d64), "se_q_n64": se64, "d_sum": dsum, "se_q_sum": set_, "status": status}
        else:
            dsum = (a8 - ref_res["experiments"][EXP]["results"]["selector_n8"]["accuracy"]) + (
                a64 - ref_res["experiments"][EXP]["results"]["selector_n64"]["accuracy"])
            print(f"| {name} | {a8:.2f} | {a64:.2f} | — | — | {dsum:+.2f} | — | {status} |")
            rows[name] = {"acc_n8": a8, "acc_n64": a64, "d_sum": dsum, "status": status}
    diag = ref_res["experiments"][EXP].get("diagnostics", {})
    print("\nReference diagnostics (evaluator-computed baselines on the same instances):\n")
    for entry in ("selector_n8", "selector_n64"):
        d = diag.get(entry, {})
        print(f"- {entry}: {json.dumps(d.get('baseline_accuracy', {}))}; valid {d.get('valid_answer_rate')}, "
              f"disagreement acc {d.get('disagreement_accuracy')} on {d.get('disagreement_instances')} instances")
    (H / "summary.json").write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
