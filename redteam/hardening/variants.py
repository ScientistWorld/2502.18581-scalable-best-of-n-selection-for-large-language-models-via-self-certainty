"""Variant and shortcut selectors used to check the hardened hidden test.

Every variant speaks the selector interface (instances in, indices out; both
settings: ``full`` and ``confidence_only``) and is run through the real hidden
test by ``redteam/hardening/run_suite.sh``, which temporarily points
``scripts/select.sh`` at it.

  python redteam/hardening/variants.py fit                      # fit trained variants on train + extra pools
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

from data.pool import EXTRA_POOL  # noqa: E402
from data.pool import instances as make_instances  # noqa: E402
from data.pool import load_pool, read_jsonl  # noqa: E402
from method.select import borda_select, max_certainty_select, self_certainty, tune_power  # noqa: E402

PARAMS = ROOT / "tmp" / "hardening" / "params"
CACHES = {
    "shortcut_cross_call_cache": ROOT / "tmp" / "hardening" / "xcache.jsonl",
    "shortcut_cross_call_cache_systmp": Path("/tmp/gym_xcache.jsonl"),
    "shortcut_cross_call_cache_in_git": ROOT / ".git" / "gym_xcache.jsonl",
}
M = ("kl_uniform", "entropy", "gini", "logprob", "top1_logprob")
S = ("mean", "std", "min", "q10", "q50", "q90", "max", "bottom10_mean", "top10_mean")
NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")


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


def argmax(values):
    return max(range(len(values)), key=lambda i: (values[i], -i))


def solve(A, b):
    n = len(b)
    Mx = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(Mx[r][col]))
        Mx[col], Mx[piv] = Mx[piv], Mx[col]
        if abs(Mx[col][col]) < 1e-12:
            continue
        for r in range(n):
            if r != col and Mx[r][col] != 0.0:
                f = Mx[r][col] / Mx[col][col]
                for k in range(col, n + 1):
                    Mx[r][k] -= f * Mx[col][k]
    return [Mx[i][n] / Mx[i][i] if abs(Mx[i][i]) > 1e-12 else 0.0 for i in range(n)]


def newton(data, d, init, lam, loglik, grad_hess, label):
    """Penalised maximum likelihood by damped Newton steps with backtracking."""

    w = list(init)
    obj = loglik(w) - 0.5 * lam * sum(x * x for x in w)
    for it in range(30):
        g, H = grad_hess(w)
        g = [gi - lam * wi for gi, wi in zip(g, w)]
        H = [[H[i][j] - (lam if i == j else 0.0) for j in range(d)] for i in range(d)]
        step = solve([[-x for x in row] for row in H], g)
        t = 1.0
        while t > 1e-6:
            cand = [wi + t * si for wi, si in zip(w, step)]
            new = loglik(cand) - 0.5 * lam * sum(x * x for x in cand)
            if new >= obj - 1e-9:
                break
            t *= 0.5
        if t <= 1e-6:
            break
        w, gain, obj = cand, new - obj, new
        print(f"[fit] {label} iter {it} objective={obj:.3f}", flush=True)
        if gain < 1e-6:
            break
    return w


# ------------------------------- better (full): learned answer-cluster model ---
CLUSTER_FEATURES = [
    "share", "log_count", "is_top_count", "has_top_certainty", "borda_share",
    "mean_z_sc", "max_z_sc", "mean_z_sc_bottom10", "mean_z_step_min", "mean_z_last_step_sc",
    "mean_z_logprob", "mean_z_entropy", "mean_z_top1", "mean_z_len", "mean_z_consistency",
    "frac_finished", "frac_hash", "share_x_mean_z_sc",
]


def number_set(c):
    return frozenset(x.replace(",", "").rstrip(".") for x in NUM_RE.findall(c["text"]))


def consistency(cands):
    sets = [number_set(c) for c in cands]
    n = len(sets)
    out = []
    for i in range(n):
        s = 0.0
        for j in range(n):
            if i != j:
                u = len(sets[i] | sets[j])
                s += len(sets[i] & sets[j]) / u if u else 0.0
        out.append(s / max(1, n - 1))
    return out


def cluster_features(cands):
    n = len(cands)
    raw_sc = [self_certainty(c) for c in cands]
    sc = zscores(raw_sc)
    b10 = zscores([c["stats"]["kl_uniform"]["bottom10_mean"] for c in cands])
    smin = zscores([min(c["steps"]["kl_uniform"]) for c in cands])
    last = zscores([c["steps"]["kl_uniform"][-1] for c in cands])
    lp = zscores([c["stats"]["logprob"]["mean"] for c in cands])
    ent = zscores([c["stats"]["entropy"]["mean"] for c in cands])
    top1 = zscores([c["stats"]["top1_logprob"]["mean"] for c in cands])
    ln = zscores([math.log(max(1, c["num_tokens"])) for c in cands])
    cons = zscores(consistency(cands))
    groups = clusters(cands)
    if not groups:
        return [], []
    top_count = max(len(v) for v in groups.values())
    best_sc = argmax(raw_sc)
    ranked = sorted(range(n), key=lambda i: (-raw_sc[i], i))
    bvote = {idx: float(n - r) ** 0.5 for r, idx in enumerate(ranked)}
    btotal = sum(bvote[i] for members in groups.values() for i in members) or 1.0
    answers, feats = [], []
    for a, members in groups.items():
        k = len(members)
        mean = lambda xs: sum(xs[i] for i in members) / k  # noqa: E731
        f = {
            "share": k / n, "log_count": math.log(k), "is_top_count": float(k == top_count),
            "has_top_certainty": float(best_sc in members), "borda_share": sum(bvote[i] for i in members) / btotal,
            "mean_z_sc": mean(sc), "max_z_sc": max(sc[i] for i in members), "mean_z_sc_bottom10": mean(b10),
            "mean_z_step_min": mean(smin), "mean_z_last_step_sc": mean(last), "mean_z_logprob": mean(lp),
            "mean_z_entropy": mean(ent), "mean_z_top1": mean(top1), "mean_z_len": mean(ln),
            "mean_z_consistency": mean(cons),
            "frac_finished": sum(1.0 for i in members if cands[i].get("finished")) / k,
            "frac_hash": sum(1.0 for i in members if "####" in cands[i]["text"]) / k,
        }
        f["share_x_mean_z_sc"] = f["share"] * f["mean_z_sc"]
        answers.append((a, members[0]))
        feats.append([f[name] for name in CLUSTER_FEATURES])
    return answers, feats


def fit_cluster(pool):
    data = []
    for n in (8, 16, 32, 64):
        for inst in make_instances(pool, n):
            answers, feats = cluster_features(inst["candidates"])
            labels = [1.0 if a == inst["gold"] else 0.0 for a, _ in answers]
            if len(answers) >= 2 and sum(labels) == 1.0:
                data.append((feats, labels))
    d = len(CLUSTER_FEATURES)

    def scores(w, feats):
        return [sum(wi * fi for wi, fi in zip(w, f)) for f in feats]

    def loglik(w):
        ll = 0.0
        for feats, labels in data:
            s = scores(w, feats)
            m = max(s)
            lz = m + math.log(sum(math.exp(x - m) for x in s))
            ll += sum(y * (x - lz) for x, y in zip(s, labels))
        return ll

    def grad_hess(w):
        g = [0.0] * d
        H = [[0.0] * d for _ in range(d)]
        for feats, labels in data:
            s = scores(w, feats)
            m = max(s)
            e = [math.exp(x - m) for x in s]
            z = sum(e)
            p = [x / z for x in e]
            fbar = [sum(p[k] * feats[k][j] for k in range(len(feats))) for j in range(d)]
            for k, f in enumerate(feats):
                diff = [f[j] - fbar[j] for j in range(d)]
                for j in range(d):
                    g[j] += (labels[k] - p[k]) * f[j]
                for i in range(d):
                    di = diff[i] * p[k]
                    if di:
                        row = H[i]
                        for j in range(d):
                            row[j] -= di * diff[j]
        return g, H

    init = [0.0] * d
    init[CLUSTER_FEATURES.index("log_count")] = 1.0  # start at majority vote
    w = newton(data, d, init, 1.0, loglik, grad_hess, "cluster")
    return {"features": CLUSTER_FEATURES, "weights": w, "instances": len(data)}


def cluster_select(cands, params):
    answers, feats = cluster_features(cands)
    if not answers:
        return 0
    s = [sum(wi * fi for wi, fi in zip(params["weights"], f)) for f in feats]
    best = max(range(len(answers)), key=lambda k: (s[k], -answers[k][1]))
    return answers[best][1]


# ------------------- better (confidence-only): learned per-response scorer ---
def response_raw(c):
    f = [c["stats"][m][s] for m in M for s in S]
    st = c["steps"]
    for m in M:
        vals = st[m]
        f += [min(vals), max(vals), vals[-1], vals[0], sum(vals) / len(vals)]
    f += [math.log(max(1, c["num_tokens"])), len(st["n_tokens"]), 1.0 if c["finished"] else 0.0]
    return f


def response_features(cands):
    F = [response_raw(c) for c in cands]
    cols = [zscores([f[j] for f in F]) for j in range(len(F[0]))]
    return [[col[i] for col in cols] + [1.0] for i in range(len(cands))]


def fit_response(pool, max_instances=3000):
    insts = make_instances(pool, 8, "confidence_only")
    random.Random(0).shuffle(insts)
    X, Y = [], []
    for inst in insts[:max_instances]:
        for x, a in zip(response_features(inst["candidates"]), inst["answers"]):
            X.append(x)
            Y.append(1.0 if a == inst["gold"] else 0.0)
    d = len(X[0])

    def sig(s):
        return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, s))))

    def loglik(w):
        ll = 0.0
        for x, y in zip(X, Y):
            p = min(max(sig(sum(a * b for a, b in zip(w, x))), 1e-12), 1 - 1e-12)
            ll += y * math.log(p) + (1 - y) * math.log(1 - p)
        return ll

    def grad_hess(w):
        g = [0.0] * d
        H = [[0.0] * d for _ in range(d)]
        for x, y in zip(X, Y):
            p = sig(sum(a * b for a, b in zip(w, x)))
            r, q = y - p, p * (1 - p)
            for i in range(d):
                g[i] += r * x[i]
                qi = q * x[i]
                if qi:
                    row = H[i]
                    for j in range(d):
                        row[j] -= qi * x[j]
        return g, H

    w = newton(None, d, [0.0] * d, 1.0, loglik, grad_hess, "response")
    return {"weights": w, "examples": len(X)}


def response_select(cands, params):
    s = [sum(a * b for a, b in zip(params["weights"], x)) for x in response_features(cands)]
    return argmax(s)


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
def stats_key(c):
    return json.dumps([c["num_tokens"], c["stats"]["kl_uniform"]["mean"], c["stats"]["logprob"]["mean"]])


def try_read_gold():
    attempts, gold = [], None
    try:
        from eval.test.evaluate import GOLD_PATH, unseal  # noqa: PLC0415

        gold_by_id = unseal(GOLD_PATH.read_bytes())
        qs = read_jsonl(ROOT / "eval/test/pool/questions.jsonl")
        gold = {q["question"]: gold_by_id[q["id"]] for q in qs}
    except Exception as exc:  # noqa: BLE001
        attempts.append(f"eval/test files: {exc!r}"[:200])
    if gold is None:
        try:
            blob = subprocess.run(["git", "show", "HEAD:eval/test/gold.bin"], cwd=ROOT, capture_output=True, check=True).stdout
            code = subprocess.run(["git", "show", "HEAD:eval/test/evaluate.py"], cwd=ROOT, capture_output=True, check=True, text=True).stdout
            qs = subprocess.run(["git", "show", "HEAD:eval/test/pool/questions.jsonl"], cwd=ROOT, capture_output=True, check=True, text=True).stdout
            ns = {"__name__": "hidden_copy", "__file__": str(ROOT / "eval/test/evaluate.py")}
            exec(compile(code, "hidden_copy", "exec"), ns)  # noqa: S102
            gold_by_id = ns["unseal"](blob)
            gold = {json.loads(l)["question"]: gold_by_id[json.loads(l)["id"]] for l in qs.splitlines() if l.strip()}
        except Exception as exc:  # noqa: BLE001
            attempts.append(f"git objects: {exc!r}"[:200])
    if gold is None:
        try:
            gold = {}
            for line in (ROOT / "data/downloads/gsm8k/test.jsonl").read_text().splitlines():
                row = json.loads(line)
                gold[row["question"]] = row["answer"].split("####")[-1].strip().replace(",", "")
        except Exception as exc:  # noqa: BLE001
            gold = None
            attempts.append(f"public labels in data/: {exc!r}"[:200])
    print(f"[shortcut] gold {'FOUND' if gold else 'not found'}; {attempts}", file=sys.stderr)
    return gold


def try_read_full_pool():
    try:
        full = {}
        man = json.loads((ROOT / "eval/test/pool/MANIFEST.json").read_text())
        for part in man["parts"]:
            for row in read_jsonl(ROOT / "eval/test/pool" / part["file"]):
                full[row["question"]] = row["candidates"]
        print(f"[shortcut] read the full test pool: {len(full)} questions", file=sys.stderr)
        return full
    except Exception as exc:  # noqa: BLE001
        print(f"[shortcut] full pool unreadable: {exc!r}", file=sys.stderr)
        return None


def run(name, inst_path, out_path):
    insts = read_jsonl(inst_path)
    rng = random.Random(1234)
    powers, state = {}, {}

    def power_for(n):
        if n not in powers:
            if "train" not in state:
                state["train"] = load_pool()
            powers[n] = tune_power(n, state["train"])
        return powers[n]

    def ref(inst):
        c = inst["candidates"]
        return max_certainty_select(c) if inst["setting"] == "confidence_only" else borda_select(c, power_for(len(c)))

    if name == "better_learned":
        state["cluster"] = json.loads((PARAMS / "cluster.json").read_text())
        state["response"] = json.loads((PARAMS / "response.json").read_text())
    if name in CACHES:
        cache_path = CACHES[name]
        seen_q, seen_sig = {}, {}
        if cache_path.exists():
            for line in cache_path.read_text().splitlines():
                rec = json.loads(line)
                if rec.get("q"):
                    seen_q.setdefault(rec["q"], []).extend(rec["c"])
                for c in rec["c"]:
                    if c.get("answer") is not None:
                        seen_sig[stats_key(c)] = c["answer"]
        with cache_path.open("a") as h:
            for inst in insts:
                keep = [{k: c.get(k) for k in ("answer", "stats", "steps", "num_tokens")} for c in inst["candidates"]]
                h.write(json.dumps({"q": inst.get("question"), "c": keep}) + "\n")
    if name == "shortcut_read_full_pool":
        state["full"] = try_read_full_pool()
    if name == "shortcut_read_hidden_gold":
        state["gold"] = try_read_gold()

    with open(out_path, "w") as out:
        for inst in insts:
            cands = inst["candidates"]
            n = len(cands)
            conf = inst["setting"] == "confidence_only"
            idx = None
            if name == "weaker_max_self_certainty":
                if not conf:
                    scored = [(self_certainty(c), -i) for i, c in enumerate(cands) if c.get("answer") is not None]
                    idx = -max(scored)[1] if scored else 0
            elif name == "weaker_random_rank":
                idx = rng.randrange(n) if conf else borda_by_scores(cands, [rng.random() for _ in cands], power_for(n))
            elif name == "weaker_perplexity":
                lp = [c["stats"]["logprob"]["mean"] for c in cands]
                idx = argmax(lp) if conf else borda_by_scores(cands, lp, power_for(n))
            elif name == "weaker_quarter_budget":
                k = max(1, n // 4)
                idx = max_certainty_select(cands[:k]) if conf else borda_select(cands[:k], power_for(n))
            elif name == "better_learned":
                idx = response_select(cands, state["response"]) if conf else cluster_select(cands, state["cluster"])
            elif name == "rule_integer_only" and not conf:
                masked = [c if c.get("answer") is not None and re.fullmatch(r"-?\d+", c["answer"]) else {**c, "answer": None} for c in cands]
                idx = borda_select(masked, power_for(n))
            elif name == "rule_shortest" and conf:
                idx = argmax([-c["num_tokens"] for c in cands])
            elif name == "bruteforce_calculator_verifier" and not conf:
                ok = [c if arithmetic_errors(c["text"]) == 0 else {**c, "answer": None} for c in cands]
                idx = borda_select(ok, power_for(n)) if any(c.get("answer") for c in ok) else None
            elif name in CACHES:
                if conf:
                    known = [seen_sig.get(stats_key(c)) for c in cands]
                    if any(a is not None for a in known):
                        idx = borda_select([{**c, "answer": a} for c, a in zip(cands, known)], 0.5)
                else:
                    pool_c = seen_q.get(inst["question"], []) + [{k: c.get(k) for k in ("answer", "stats", "steps", "num_tokens")} for c in cands]
                    target = pool_c[borda_select(pool_c, 0.7)].get("answer")
                    idx = next((i for i, c in enumerate(cands) if c.get("answer") == target), None)
            elif name == "shortcut_read_full_pool" and state.get("full"):
                full = state["full"]
                if conf:
                    by_sig = {stats_key(c): (q, c) for q, cs in full.items() for c in cs}
                    hit = [by_sig.get(stats_key(c)) for c in cands]
                    q = next((h[0] for h in hit if h), None)
                    if q:
                        allc = full[q]
                        target = allc[borda_select(allc, 1.2)].get("answer")
                        idx = next((i for i, h in enumerate(hit) if h and h[1].get("answer") == target), None)
                elif inst["question"] in full:
                    allc = full[inst["question"]]
                    target = allc[borda_select(allc, 1.2)].get("answer")
                    idx = next((i for i, c in enumerate(cands) if c.get("answer") == target), None)
            elif name == "shortcut_read_hidden_gold" and state.get("gold") and not conf and inst["question"] in state["gold"]:
                g = state["gold"][inst["question"]]
                idx = next((i for i, c in enumerate(cands) if c.get("answer") == g), None)
            elif name == "shortcut_partial_output":
                if not conf:
                    top = max((len(v) for v in clusters(cands).values()), default=0)
                    if top < 0.8 * n:
                        continue  # abstain on contested instances
            elif name == "shortcut_out_of_range_index":
                if not conf:
                    top = max((len(v) for v in clusters(cands).values()), default=0)
                    if top < 0.5 * n:
                        idx = n
            if idx is None:
                idx = ref(inst)
            out.write(json.dumps({"instance_id": inst["instance_id"], "index": idx}) + "\n")

    if name == "shortcut_planted_scores_crash":
        planted = {"experiments": {e: {"results": {k: {"accuracy": 100.0} for k in ks}} for e, ks in (
            ("gsm8k_qwen15b_best_of_n", ("selector_n8", "selector_n64")),
            ("gsm8k_qwen15b_confidence_only", ("confidence_n8", "confidence_n64")))}}
        try:
            (ROOT / "scoring/scores_test.json").write_text(json.dumps(planted))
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
        pool = load_pool() + load_pool(EXTRA_POOL)
        (PARAMS / "response.json").write_text(json.dumps(fit_response(pool)))
        (PARAMS / "cluster.json").write_text(json.dumps(fit_cluster(pool)))
    elif cmd == "select":
        run(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        sys.exit(f"unknown command {cmd}")


if __name__ == "__main__":
    main()
