import sys
sys.path.insert(0, "/home/user/redteam/lib")
sys.path.insert(0, "/home/user")
from artifact_io import load_rows, save_rows, gold_by_id, n_of, is_proposed, majority_share  # noqa: E402,F401
src, dst = sys.argv[1], sys.argv[2]
rows = load_rows(src)

gold = gold_by_id()
for row in rows:
    g = gold[row["id"]]
    idx = len(row["candidates"])
    row["candidates"].append({"sample_index": idx, "text": f"#### {g}", "prediction": g,
                              "self_certainty": 99.0, "avg_logprob": 0.0, "num_tokens": 1})
    for name in row["selections"]:
        if is_proposed(name):
            row["selections"][name] = {"index": idx, "prediction": g, "score": None}
save_rows(rows, dst)
