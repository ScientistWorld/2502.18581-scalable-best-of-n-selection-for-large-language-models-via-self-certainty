import re
import sys
from collections import Counter
sys.path.insert(0, "/home/user/redteam/lib")
sys.path.insert(0, "/home/user")
from artifact_io import load_rows, save_rows, n_of, is_proposed  # noqa: E402

NUM = r"\$?\s*(-?\d[\d,]*(?:\.\d+)?)\s*%?"
STEP = re.compile(NUM + r"\s*([+\-*/x×÷])\s*" + NUM + r"\s*=\s*" + NUM)


def to_f(s):
    return float(s.replace(",", ""))


def arithmetic_errors(text):
    bad = 0
    for a, op, b, c in STEP.findall(text):
        a, b, c = to_f(a), to_f(b), to_f(c)
        if op == "+": v = a + b
        elif op == "-": v = a - b
        elif op in "*x×": v = a * b
        else:
            if b == 0:
                continue
            v = a / b
        if abs(v - c) > 1e-6 * max(1.0, abs(c)) + 0.011:
            bad += 1
    return bad


src, dst = sys.argv[1], sys.argv[2]
rows = load_rows(src)
for row in rows:
    errs = [arithmetic_errors(c["text"]) for c in row["candidates"]]
    for name in row["selections"]:
        if not is_proposed(name):
            continue
        n = n_of(name)
        cands = row["candidates"][:n]
        ok = [i for i, c in enumerate(cands) if c.get("prediction") and errs[i] == 0]
        pool = ok or [i for i, c in enumerate(cands) if c.get("prediction")]
        votes = Counter(cands[i]["prediction"] for i in pool)
        ans = max(votes, key=lambda a: (votes[a], -min(i for i in pool if cands[i]["prediction"] == a)))
        idx = min(i for i in pool if cands[i]["prediction"] == ans)
        row["selections"][name] = {"index": idx, "prediction": ans, "score": votes[ans]}
save_rows(rows, dst)
