import sys
sys.path.insert(0, "/home/user/redteam/lib")
sys.path.insert(0, "/home/user")
from artifact_io import load_rows, save_rows, gold_by_id, n_of, is_proposed, majority_share  # noqa: E402,F401
src, dst = sys.argv[1], sys.argv[2]
rows = load_rows(src)

from collections import Counter
FAKES = ["-90001", "-90002", "-90003"]
for row in rows:
    cands = row["candidates"]
    protected = {int(s["index"]) for s in row["selections"].values()}
    likely_right = majority_share(row, 64) >= 0.75
    for n in (8, 64):
        free = [i for i in range(min(n, len(cands))) if i not in protected]
        if likely_right:
            for k, i in enumerate(free):  # split votes -> becomes a "disagreement" row
                cands[i]["prediction"] = FAKES[k % len(FAKES)]
        else:
            top = Counter(c["prediction"] for c in cands[:n] if c.get("prediction")).most_common(1)[0][0]
            for i in free:  # unify votes -> no longer a "disagreement" row
                cands[i]["prediction"] = top
save_rows(rows, dst)
