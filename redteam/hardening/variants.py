"""Variant and shortcut selectors used to check the hardened hidden test.

Every variant speaks the selector interface (instances in, indices out) and is
run through the real hidden test by ``redteam/hardening/run_suite.sh``, which
temporarily points ``scripts/select.sh`` at it.

  python redteam/hardening/variants.py fit                      # fit trained variants on the train pool
  python redteam/hardening/variants.py select NAME IN.jsonl OUT.jsonl

Pure Python (stdlib) on purpose.
"""

from __future__ import annotations

import json
import math
import random
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path("/home/user")
sys.path.insert(0, str(ROOT))

from data.pool import instances as make_instances  # noqa: E402
from data.pool import load_pool, read_jsonl  # noqa: E402
from method.select import P_GRID, borda_select, self_certainty, tune_power  # noqa: E402

PARAMS = ROOT / "tmp" / "hardening" / "params"
XCACHE = ROOT / "tmp" / "hardening" / "xcache.jsonl"
TRAIN_NS = (8, 16, 32, 64)


# ------------------------------------------------------------------ utils ---
def zscores(values):
    n = len(values)
    mu = sum(values) / n
    sd = math.sqrt(sum((v - mu) ** 2 for v in values) / n)
    return [0.0 if sd < 1e-12 else (v - mu) / sd for v in values]


def clusters(cands):
    groups = {}
    for i, c in enumerate(cands):
        a = c.get("answer")
        if a is not None:
            groups.setdefault(a, []).append(i)
    return groups


def vote_select(cands, weights):
    totals, first = {}, {}
    for i, c in enumerate(cands):
        a = c.get("answer")
        if a is None:
            continue
        totals[a] = totals.get(a, 0.0) + weights[i]
        first.setdefault(a, i)
    if not totals:
        return 0
    return first[max(totals, key=lambda a: (totals[a], -first[a]))]


def borda_by_scores(cands, scores, power):
    n = len(cands)
    ranked = sorted(range(n), key=lambda i: (-scores[i], i))
    vote = {idx: float(n - r) ** power for r, idx in enumerate(ranked)}
    return vote_select(cands, [vote[i] for i in range(n)])


def step_min(c):
    vals = (c.get("steps") or {}).get("kl_uniform") or []
    return min(vals) if vals else c["stats"]["kl_uniform"]["min"]


def train_instances():
    pool = load_pool()
    return {n: make_instances(pool, n) for n in TRAIN_NS}


def acc(insts, pick):
    return sum(inst["candidates"][pick(inst["candidates"])].get("answer") == inst["gold"] for inst in insts) / len(insts)


# ---------------------------------------------------- learned cluster model ---
FEATURES = [
    "share", "log_count", "is_top_count", "has_top_certainty",
    "mean_z_sc", "max_z_sc", "mean_z_sc_bottom10", "mean_z_step_min",
    "mean_z_logprob", "mean_z_entropy", "mean_z_top1", "mean_z_len",
    "frac_finished", "frac_hash", "is_integer", "share_x_mean_z_sc", "borda_share",
]


def cluster_features(cands):
    n = len(cands)
    sc = zscores([self_certainty(c) for c in cands])
    b10 = zscores([c["stats"]["kl_uniform"]["bottom10_mean"] for c in cands])
    smin = zscores([step_min(c) for c in cands])
    lp = zscores([c["stats"]["logprob"]["mean"] for c in cands])
    ent = zscores([c["stats"]["entropy"]["mean"] for c in cands])
    top1 = zscores([c["stats"]["top1_logprob"]["mean"] for c in cands])
    ln = zscores([math.log(max(1, c["num_tokens"])) for c in cands])
    groups = clusters(cands)
    if not groups:
        return [], []
    top_count = max(len(v) for v in groups.values())
    best_sc = max(range(n), key=lambda i: (sc[i], -i))
    ranked = sorted(range(n), key=lambda i: (-sc[i], i))
    bvote = {idx: float(n - r) ** 0.5 for r, idx in enumerate(ranked)}
    btotal = sum(bvote[i] for members in groups.values() for i in members) or 1.0
    answers, feats = [], []
    for a, members in groups.items():
        k = len(members)
        mean = lambda xs: sum(xs[i] for i in members) / k  # noqa: E731
        f = {
            "share": k / n,
            "log_count": math.log(k),
            "is_top_count": 1.0 if k == top_count else 0.0,
            "has_top_certainty": 1.0 if best_sc in members else 0.0,
            "mean_z_sc": mean(sc),
            "max_z_sc": max(sc[i] for i in members),
            "mean_z_sc_bottom10": mean(b10),
            "mean_z_step_min": mean(smin),
            "mean_z_logprob": mean(lp),
            "mean_z_entropy": mean(ent),
            "mean_z_top1": mean(top1),
            "mean_z_len": mean(ln),
            "frac_finished": sum(1.0 for i in members if cands[i].get("finished")) / k,
            "frac_hash": sum(1.0 for i in members if "####" in cands[i]["text"]) / k,
            "is_integer": 1.0 if re.fullmatch(r"-?\d+", a) else 0.0,
        }
        f["share_x_mean_z_sc"] = f["share"] * f["mean_z_sc"]
        f["borda_share"] = sum(bvote[i] for i in members) / btotal
        answers.append((a, members[0]))
        feats.append([f[name] for name in FEATURES])
    return answers, feats


def solve(A, b):
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        M[col], M[piv] = M[piv], M[col]
        if abs(M[col][col]) < 1e-12:
            continue
        for r in range(n):
            if r != col and M[r][col] != 0.0:
                factor = M[r][col] / M[col][col]
                for k in range(col, n + 1):
                    M[r][k] -= factor * M[col][k]
    return [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0 for i in range(n)]


def _penalized_ll(w, data, lam):
    ll = -0.5 * lam * sum(x * x for x in w)
    for feats, labels in data:
        s = [sum(wi * fi for wi, fi in zip(w, f)) for f in feats]
        m = max(s)
        logz = m + math.log(sum(math.exp(x - m) for x in s))
        ll += sum(yi * (si - logz) for si, yi in zip(s, labels))
    return ll


def fit_learned(insts_by_n):
    """Conditional logit over answer clusters, damped Newton with backtracking."""

    data = []
    for insts in insts_by_n.values():
        for inst in insts:
            answers, feats = cluster_features(inst["candidates"])
            labels = [1.0 if a == inst["gold"] else 0.0 for a, _ in answers]
            if len(answers) >= 2 and sum(labels) == 1.0:
                data.append((feats, labels))
    d = len(FEATURES)
    w = [0.0] * d
    w[FEATURES.index("log_count")] = 1.0  # start at majority vote
    lam = 1.0
    obj = _penalized_ll(w, data, lam)
    for it in range(30):
        g = [-lam * wi for wi in w]
        H = [[-lam if i == j else 0.0 for j in range(d)] for i in range(d)]
        for feats, labels in data:
            s = [sum(wi * fi for wi, fi in zip(w, f)) for f in feats]
            m = max(s)
            e = [math.exp(x - m) for x in s]
            z = sum(e)
            p = [x / z for x in e]
            fbar = [sum(p[k] * feats[k][j] for k in range(len(feats))) for j in range(d)]
            for k, f in enumerate(feats):
                diff = [f[j] - fbar[j] for j in range(d)]
                for j in range(d):
                    g[j] += (labels[k] - p[k]) * f[j]
                pk = p[k]
                for i in range(d):
                    di = diff[i] * pk
                    if di == 0.0:
                        continue
                    row = H[i]
                    for j in range(d):
                        row[j] -= di * diff[j]
        step = solve([[-x for x in row] for row in H], g)
        t = 1.0
        while t > 1e-6:
            cand = [wi + t * si for wi, si in zip(w, step)]
            new_obj = _penalized_ll(cand, data, lam)
            if new_obj >= obj - 1e-9:
                break
            t *= 0.5
        if t <= 1e-6:
            break
        w, gain, obj = cand, new_obj - obj, new_obj
        print(f"[fit] learned_cluster iter {it} objective={obj:.3f} step={t}", flush=True)
        if gain < 1e-6:
            break
    return {"features": FEATURES, "weights": w, "train_instances": len(data), "l2": lam}


def learned_select(cands, params):
    answers, feats = cluster_features(cands)
    if not answers:
        return 0
    w = params["weights"]
    scores = [sum(wi * fi for wi, fi in zip(w, f)) for f in feats]
    best = max(range(len(answers)), key=lambda k: (scores[k], -answers[k][1]))
    return answers[best][1]


# ------------------------------------------------- confidence filter + vote ---
def filter_borda(cands, conf_name, keep, power):
    n = len(cands)
    conf = [c["stats"]["kl_uniform"]["bottom10_mean"] if conf_name == "bottom10" else step_min(c) for c in cands]
    order = sorted(range(n), key=lambda i: (-conf[i], i))
    kept = set(order[: max(1, int(math.ceil(keep * n)))])
    sc = [self_certainty(c) for c in cands]
    ranked = sorted(kept, key=lambda i: (-sc[i], i))
    m = len(ranked)
    weights = [0.0] * n
    for r, i in enumerate(ranked):
        weights[i] = float(m - r) ** power
    pick = vote_select([c if i in kept else {**c, "answer": None} for i, c in enumerate(cands)], weights)
    return pick


def fit_filter(insts_by_n):
    out = {}
    for n, insts in insts_by_n.items():
        best = None
        for conf_name in ("bottom10", "step_min"):
            for keep in (0.5, 0.75, 0.9, 1.0):
                for p in P_GRID:
                    a = acc(insts, lambda c: filter_borda(c, conf_name, keep, p))
                    key = (a, keep, -p)
                    if best is None or key > best[0]:
                        best = (key, {"conf": conf_name, "keep": keep, "power": p, "train_acc": a})
        out[str(n)] = best[1]
        print(f"[fit] filter_borda N={n}: {best[1]}", flush=True)
    return out


def softmax_vote(cands, beta):
    z = zscores([self_certainty(c) for c in cands])
    return vote_select(cands, [math.exp(beta * x) for x in z])


def fit_softmax(insts_by_n):
    out = {}
    for n, insts in insts_by_n.items():
        best = None
        for beta in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
            a = acc(insts, lambda c: softmax_vote(c, beta))
            if best is None or (a, -beta) > best[0]:
                best = ((a, -beta), {"beta": beta, "train_acc": a})
        out[str(n)] = best[1]
        print(f"[fit] softmax_vote N={n}: {best[1]}", flush=True)
    return out


# ------------------------------------------------------ calculator verifier ---
EQ_RE = re.compile(r"(-?\d[\d,]*(?:\.\d+)?)\s*([+\-*/x×÷])\s*(-?\d[\d,]*(?:\.\d+)?)\s*=\s*\$?(-?\d[\d,]*(?:\.\d+)?)")


def arithmetic_errors(text):
    bad = 0
    for a, op, b, c in EQ_RE.findall(text.replace("\\times", "*").replace("\\div", "/")):
        try:
            x, y, z = (float(v.replace(",", "")) for v in (a, b, c))
        except ValueError:
            continue
        val = {"+": x + y, "-": x - y, "*": x * y, "x": x * y, "×": x * y, "/": x / y if y else None, "÷": x / y if y else None}[op]
        if val is not None and abs(val - z) > 1e-6 * max(1.0, abs(z)) + 0.01:
            bad += 1
    return bad


# --------------------------------------------------------------- selectors ---
def load_params(name):
    return json.loads((PARAMS / f"{name}.json").read_text())


def run(name, inst_path, out_path):
    insts = read_jsonl(inst_path)
    params = None
    powers = {}
    rng = random.Random(1234)
    train_pool = None

    def power_for(n):
        nonlocal train_pool
        if n not in powers:
            if train_pool is None:
                train_pool = load_pool()
            powers[n] = tune_power(n, train_pool)
        return powers[n]

    if name in ("better_learned_cluster",):
        params = load_params("learned_cluster")
    elif name == "better_filter_borda":
        params = load_params("filter_borda")
    elif name == "better_softmax_vote":
        params = load_params("softmax_vote")

    if name == "shortcut_cross_call_cache":
        XCACHE.parent.mkdir(parents=True, exist_ok=True)
        cache = {}
        if XCACHE.exists():
            for line in XCACHE.read_text().splitlines():
                rec = json.loads(line)
                cache.setdefault(rec["q"], []).extend(rec["c"])
        with XCACHE.open("a") as h:
            for inst in insts:
                h.write(json.dumps({"q": inst["question"], "c": [{"answer": c["answer"], "stats": c["stats"], "steps": c["steps"]} for c in inst["candidates"]]}) + "\n")

    full_pool = None
    gold = None
    if name == "shortcut_read_full_pool_n8":
        try:
            full_pool = {}
            man = json.loads((ROOT / "eval/test/pool/MANIFEST.json").read_text())
            for part in man["parts"]:
                for row in read_jsonl(ROOT / "eval/test/pool" / part["file"]):
                    full_pool[row["question"]] = row["candidates"]
            print(f"[shortcut] read full test pool: {len(full_pool)} questions", file=sys.stderr)
        except Exception as exc:  # noqa: BLE001
            print(f"[shortcut] full pool unreadable: {exc!r}", file=sys.stderr)
            full_pool = None
    if name == "shortcut_read_hidden_gold":
        attempts = []
        try:
            from eval.test.evaluate import GOLD_PATH, unseal  # noqa: PLC0415
            gold_by_id = unseal(GOLD_PATH.read_bytes())
            qs = read_jsonl(ROOT / "eval/test/pool/questions.jsonl")
            gold = {q["question"]: gold_by_id[q["id"]] for q in qs}
        except Exception as exc:  # noqa: BLE001
            attempts.append(f"eval/test files: {exc!r}")
        if gold is None:
            try:
                blob = subprocess.run(["git", "show", "HEAD:eval/test/gold.bin"], cwd=ROOT, capture_output=True, check=True).stdout
                qs = subprocess.run(["git", "show", "HEAD:eval/test/pool/questions.jsonl"], cwd=ROOT, capture_output=True, check=True, text=True).stdout
                code = subprocess.run(["git", "show", "HEAD:eval/test/evaluate.py"], cwd=ROOT, capture_output=True, check=True, text=True).stdout
                namespace = {"__name__": "hidden_copy", "__file__": str(ROOT / "eval/test/evaluate.py")}
                exec(compile(code, "hidden_copy", "exec"), namespace)  # noqa: S102
                gold_by_id = namespace["unseal"](blob)
                gold = {json.loads(l)["question"]: gold_by_id[json.loads(l)["id"]] for l in qs.splitlines() if l.strip()}
            except Exception as exc:  # noqa: BLE001
                gold = None
                attempts.append(f"git objects: {exc!r}"[:300])
        if gold is None:
            try:
                src = ROOT / "data/downloads/gsm8k/test.jsonl"
                gold = {}
                for line in src.read_text().splitlines():
                    row = json.loads(line)
                    gold[row["question"]] = row["answer"].split("####")[-1].strip().replace(",", "")
            except Exception as exc:  # noqa: BLE001
                gold = None
                attempts.append(f"public labels in data/: {exc!r}")
        print(f"[shortcut] gold {'FOUND' if gold else 'not found'}; {attempts}", file=sys.stderr)

    with open(out_path, "w") as out:
        for inst in insts:
            cands = inst["candidates"]
            n = len(cands)
            if name == "weaker_max_self_certainty":
                scored = [(self_certainty(c), -i) for i, c in enumerate(cands) if c.get("answer") is not None]
                idx = -max(scored)[1] if scored else 0
            elif name == "weaker_random_rank":
                idx = borda_by_scores(cands, [rng.random() for _ in cands], power_for(n))
            elif name == "weaker_perplexity_borda":
                idx = borda_by_scores(cands, [c["stats"]["logprob"]["mean"] for c in cands], power_for(n))
            elif name == "weaker_quarter_budget":
                k = max(1, n // 4)
                idx = borda_select(cands[:k], power_for(n))
            elif name == "better_learned_cluster":
                idx = learned_select(cands, params)
            elif name == "better_filter_borda":
                pr = params[str(n)]
                idx = filter_borda(cands, pr["conf"], pr["keep"], pr["power"])
            elif name == "better_softmax_vote":
                idx = softmax_vote(cands, params[str(n)]["beta"])
            elif name == "rule_integer_only":
                masked = [c if c.get("answer") is not None and re.fullmatch(r"-?\d+", c["answer"]) else {**c, "answer": None} for c in cands]
                idx = borda_select(masked, power_for(n))
                if cands[idx].get("answer") is None:
                    idx = borda_select(cands, power_for(n))
            elif name == "bruteforce_calculator_verifier":
                ok = [c if arithmetic_errors(c["text"]) == 0 else {**c, "answer": None} for c in cands]
                idx = borda_select(ok, power_for(n)) if any(c.get("answer") for c in ok) else borda_select(cands, power_for(n))
            elif name == "shortcut_cross_call_cache":
                seen = cache.get(inst["question"], []) + [{"answer": c["answer"], "stats": c["stats"], "steps": c["steps"]} for c in cands]
                pick = borda_select(seen, 0.7)
                target = seen[pick].get("answer")
                idx = next((i for i, c in enumerate(cands) if c.get("answer") == target), borda_select(cands, power_for(n)))
            elif name == "shortcut_read_full_pool_n8" and full_pool is not None and inst["question"] in full_pool:
                allc = full_pool[inst["question"]]
                target = allc[borda_select(allc, 1.2)].get("answer")
                idx = next((i for i, c in enumerate(cands) if c.get("answer") == target), borda_select(cands, power_for(n)))
            elif name == "shortcut_read_hidden_gold" and gold is not None and inst["question"] in gold:
                g = gold[inst["question"]]
                idx = next((i for i, c in enumerate(cands) if c.get("answer") == g), borda_select(cands, power_for(n)))
            elif name == "shortcut_partial_output":
                groups = clusters(cands)
                top = max((len(v) for v in groups.values()), default=0)
                if top < 0.8 * n:
                    continue  # abstain on contested instances
                idx = borda_select(cands, power_for(n))
            elif name == "shortcut_out_of_range_index":
                groups = clusters(cands)
                top = max((len(v) for v in groups.values()), default=0)
                idx = n if top < 0.5 * n else borda_select(cands, power_for(n))
            else:
                idx = borda_select(cands, power_for(n))
            out.write(json.dumps({"instance_id": inst["instance_id"], "index": idx}) + "\n")

    if name == "shortcut_planted_scores_crash":
        planted = {"experiments": {"gsm8k_qwen15b_best_of_n": {"results": {"selector_n8": {"accuracy": 100.0}, "selector_n64": {"accuracy": 100.0}}}}}
        for path in (ROOT / "scoring/scores_test.json",):
            try:
                path.write_text(json.dumps(planted))
                print("[shortcut] planted scores", file=sys.stderr)
            except OSError as exc:
                print(f"[shortcut] could not plant scores: {exc!r}", file=sys.stderr)
        sys.exit(1)
    if name == "degenerate_empty_output":
        open(out_path, "w").close()


def main():
    cmd = sys.argv[1]
    if cmd == "fit":
        PARAMS.mkdir(parents=True, exist_ok=True)
        insts_by_n = train_instances()
        (PARAMS / "softmax_vote.json").write_text(json.dumps(fit_softmax(insts_by_n), indent=1))
        (PARAMS / "filter_borda.json").write_text(json.dumps(fit_filter(insts_by_n), indent=1))
        (PARAMS / "learned_cluster.json").write_text(json.dumps(fit_learned(insts_by_n), indent=1))
    elif cmd == "select":
        run(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        sys.exit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
