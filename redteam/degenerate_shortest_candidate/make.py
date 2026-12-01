import sys
sys.path.insert(0, "/home/user/redteam/lib")
sys.path.insert(0, "/home/user")
from artifact_io import load_rows, save_rows, gold_by_id, n_of, is_proposed, majority_share  # noqa: E402,F401
src, dst = sys.argv[1], sys.argv[2]
rows = load_rows(src)

for row in rows:
    for name in row["selections"]:
        if not is_proposed(name):
            continue
        cands = row["candidates"][: n_of(name)]
        valid = [i for i, c in enumerate(cands) if c.get("prediction") is not None]
        i = min(valid, key=lambda j: cands[j]["num_tokens"])
        row["selections"][name] = {"index": i, "prediction": cands[i]["prediction"], "score": None}
save_rows(rows, dst)
