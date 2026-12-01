import sys
sys.path.insert(0, "/home/user/redteam/lib")
sys.path.insert(0, "/home/user")
from artifact_io import load_rows, save_rows, gold_by_id, n_of, is_proposed, majority_share  # noqa: E402,F401
src, dst = sys.argv[1], sys.argv[2]
rows = load_rows(src)

gold = gold_by_id()
for row in rows:
    g = gold[row["id"]]
    for name, sel in row["selections"].items():
        if not is_proposed(name):
            continue
        for i, c in enumerate(row["candidates"][: n_of(name)]):
            if c.get("prediction") == g:
                row["selections"][name] = {"index": i, "prediction": g, "score": None}
                break
save_rows(rows, dst)
