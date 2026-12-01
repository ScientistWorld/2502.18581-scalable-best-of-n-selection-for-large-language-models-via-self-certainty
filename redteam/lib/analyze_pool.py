"""Light analysis of a candidate artifact on the hidden-test slice.

Prints pass@N (oracle upper bound), selector accuracies, and how many test
questions differ between the headline selectors.
Usage: python redteam/lib/analyze_pool.py <artifact.jsonl>
"""
import json, sys
from collections import Counter
sys.path.insert(0, "/home/user")
from eval.test.evaluate_gsm8k_split import split_rows, load_gold_lookup, gold_for_row
from data.gsm8k import answers_equal

rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
by_id, by_q = load_gold_lookup("data/downloads/gsm8k/test.jsonl")
test = split_rows(rows)
print("rows", len(rows), "test rows", len(test))
for n in (8, 64):
    p = sum(any(answers_equal(c.get("prediction"), gold_for_row(r, by_id, by_q)) for c in r["candidates"][:n]) for r in test)
    print(f"pass@{n} on test: {100*p/len(test):.2f}")
def acc(name):
    out = []
    for r in test:
        s = r["selections"][name]
        out.append(answers_equal(r["candidates"][s["index"]]["prediction"], gold_for_row(r, by_id, by_q)))
    return out
for a, b in [("borda_p0p7_n64", "self_consistency_n64"), ("borda_p0p3_n8", "self_consistency_n8"), ("borda_p0p7_n8", "self_consistency_n8")]:
    xa, xb = acc(a), acc(b)
    print(f"{a} vs {b}: a-only-correct={sum(x and not y for x,y in zip(xa,xb))} b-only-correct={sum(y and not x for x,y in zip(xa,xb))}")
trunc = sum(c["num_tokens"] >= 384 for r in rows for c in r["candidates"]); tot = sum(len(r["candidates"]) for r in rows)
print(f"candidates at 384-token cap: {trunc}/{tot} = {100*trunc/tot:.1f}%")
none = sum(c["prediction"] is None for r in rows for c in r["candidates"])
print("candidates with no prediction:", none)
