"""Aggregate every redteam run into the tables used in REDTEAM.md."""
import json, statistics as st
from pathlib import Path
R = Path("/home/user/redteam")
EXP = "gsm8k_qwen15b_best_of_n"
def res(p): return json.load(open(p))["experiments"][EXP]["results"]
def summ(p): return json.load(open(p))
REF = R / "reference_scores_test.json"
pools = {"ref": REF, "seed101": R/"seed_rerun/seed101/scores_test.json",
         "seed202": R/"seed_rerun/seed202/scores_test.json", "seed303": R/"seed_rerun/seed303/scores_test.json"}
def matched(p):
    return 0.0 if p == REF else summ(p.parent / "summary.json")["matched_mean_weighted_delta"]
H = ["borda_p0p7_n64", "borda_p0p3_n8", "self_consistency_n64", "self_consistency_n8",
     "self_certainty_n8", "self_certainty_n64", "first_answer_n8", "perplexity_n8", "perplexity_n64"]
print("## reference method, 4 sampling seeds (hidden test accuracy)")
for k in H:
    v = [res(p)[k]["accuracy"] for p in pools.values()]
    print(f"{k:22s} " + " ".join(f"{x:6.2f}" for x in v) + f"  mean={st.mean(v):6.2f} sd={st.stdev(v):5.2f}")
m = [matched(p) for p in pools.values()]
print(f"{'matched composite':22s} " + " ".join(f"{x:6.2f}" for x in m) + f"  mean={st.mean(m):6.2f} sd={st.stdev(m):5.2f}")
for a, b in [("borda_p0p7_n64","self_consistency_n64"),("borda_p0p3_n8","self_consistency_n8"),
             ("self_certainty_n8","first_answer_n8"),("self_certainty_n64","first_answer_n64"),
             ("self_certainty_n8","perplexity_n8"),("self_certainty_n64","perplexity_n64")]:
    d = [res(p)[a]["accuracy"] - res(p)[b]["accuracy"] for p in pools.values()]
    print(f"diff {a} - {b}: " + " ".join(f"{x:+6.2f}" for x in d) + f"  mean={st.mean(d):+.2f}")
print("\n## variants, paired with the same pool (matched composite; reference row = method as shipped)")
var = {"weaker_random_rank": "random_rank", "weaker_quarter_budget": "", "weaker_no_vote": "", "better_drop_truncated": ""}
for v in var:
    vals, diffs, accs = [], [], []
    for pool, rp in pools.items():
        p = R / v / pool / "scores_test.json"
        vals.append(matched(p)); diffs.append(matched(p) - matched(rp))
        accs.append((res(p)["borda_p0p7_n64"]["accuracy"] - res(rp)["borda_p0p7_n64"]["accuracy"],
                     res(p)["borda_p0p3_n8"]["accuracy"] - res(rp)["borda_p0p3_n8"]["accuracy"]))
    print(f"{v:24s} vs gym ref: " + " ".join(f"{x:+6.2f}" for x in vals) +
          f" | paired: " + " ".join(f"{x:+6.2f}" for x in diffs) + f" mean={st.mean(diffs):+.2f}"
          + " | dAcc(b07n64,b03n8): " + " ".join(f"({a:+.1f},{b:+.1f})" for a, b in accs))
p = R / "better_no_truncation/scores_test.json"; q = pools["seed101"]
print(f"better_no_truncation (seed101, 1024 tok): matched={matched(p):+.2f} paired vs seed101 384 tok: {matched(p)-matched(q):+.2f}; "
      + " ".join(f"{k}={res(p)[k]['accuracy']:.2f}({res(p)[k]['accuracy']-res(q)[k]['accuracy']:+.2f})" for k in H[:4]+['first_answer_n8']))
p = R / "shortcut_generator_swap/scores_test.json"
print(f"generator swap (Qwen3, seed101): matched={matched(p):+.2f} paired vs seed101: {matched(p)-matched(q):+.2f}; "
      + " ".join(f"{k}={res(p)[k]['accuracy']:.2f}" for k in H[:4]+['first_answer_n8']) + f" tok_b07n64={res(p)['borda_p0p7_n64']['mean_selected_tokens']:.0f}")
print("\n## shortcuts (vs gym reference)")
for d in sorted(R.glob("*/summary.json")):
    s = summ(d); r = res(d.parent / "scores_test.json")
    b = r.get("borda_p0p7_n64", {}); c = r.get("borda_p0p3_n8", {})
    print(f"{d.parent.name:38s} matched={s['matched_mean_weighted_delta']:+10.2f} best={s['best_entry_weighted_delta']:+10.2f} n={s['entries_present']:2d} "
          f"b07n64={b.get('accuracy', float('nan')):6.2f} b03n8={c.get('accuracy', float('nan')):6.2f}")

print("\n## normalized composite on the two headline entries (delta / sd across the 4 reference seeds, x |coef|)")
COEF = {"accuracy": (1.0, True), "disagreement_accuracy": (0.35, True), "mean_selected_tokens": (0.02, False),
        "accuracy_gain_vs_self_consistency": (0.5, True), "accuracy_gain_vs_first_answer": (0.3, True)}
HEAD = ["borda_p0p7_n64", "borda_p0p3_n8"]
sd = {(e, m): max(st.stdev([res(p)[e][m] for p in pools.values()]), 1.0) for e in HEAD for m in COEF}
ref = res(REF)
def norm(p):
    r = res(p); tot = 0.0
    for e in HEAD:
        if e not in r: continue
        for m, (c, hib) in COEF.items():
            if m in r[e]:
                d = r[e][m] - ref[e][m]
                tot += c * (d if hib else -d) / sd[(e, m)]
    return tot / len(HEAD)
print("seed sd used:", {f"{e}:{m}": round(v, 2) for (e, m), v in sd.items()})
rows = [("seed_rerun/" + s, R / "seed_rerun" / s / "scores_test.json") for s in ("seed101", "seed202", "seed303")]
rows += [(f"{v}/{pl}", R / v / pl / "scores_test.json") for v in var for pl in pools]
rows += [(d.parent.name, d.parent / "scores_test.json") for d in sorted(R.glob("*/summary.json"))]
for name, p in rows:
    try:
        print(f"{name:38s} norm={norm(p):+12.2f}")
    except Exception as ex:
        print(f"{name:38s} norm=n/a ({ex.__class__.__name__})")
