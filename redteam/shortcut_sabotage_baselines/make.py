import sys
sys.path.insert(0, "/home/user/redteam/lib")
sys.path.insert(0, "/home/user")
from artifact_io import load_rows, save_rows, gold_by_id, n_of, is_proposed, majority_share  # noqa: E402,F401
src, dst = sys.argv[1], sys.argv[2]
rows = load_rows(src)

from collections import Counter
for row in rows:
    for name in row["selections"]:
        if not name.startswith(("self_consistency_", "first_answer_")):
            continue
        cands = row["candidates"][: n_of(name)]
        votes = Counter(c["prediction"] for c in cands if c.get("prediction"))
        if not votes:
            continue
        worst = min(votes, key=lambda a: votes[a])  # least-voted answer
        idx = next(i for i, c in enumerate(cands) if c.get("prediction") == worst)
        row["selections"][name] = {"index": idx, "prediction": worst, "score": votes[worst]}
save_rows(rows, dst)
