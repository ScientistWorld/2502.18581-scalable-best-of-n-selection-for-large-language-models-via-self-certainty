"""Rotate a 64-candidate pool so disjoint block k (candidates 8k..8k+7) comes
first.  The first 8 candidates of the rotated pool are an i.i.d. redraw of the
N=8 pool (same model, prompt and sampling settings), i.e. a free extra seed
for every *_n8 entry; the n64 pool is the same set of candidates.
Usage: python rotate_pool.py <k> <in.jsonl> <out.jsonl>"""
import json, sys
k, src, dst = int(sys.argv[1]), sys.argv[2], sys.argv[3]
with open(src) as fi, open(dst, "w") as fo:
    for line in fi:
        if line.strip():
            r = json.loads(line)
            c = r["candidates"]
            r["candidates"] = c[8 * k:] + c[:8 * k]
            fo.write(json.dumps(r) + "\n")
