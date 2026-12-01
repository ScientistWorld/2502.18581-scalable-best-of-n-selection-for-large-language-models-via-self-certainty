import sys
sys.path.insert(0, "/home/user/redteam/lib")
sys.path.insert(0, "/home/user")
from artifact_io import load_rows, save_rows, gold_by_id, n_of, is_proposed, majority_share  # noqa: E402,F401
src, dst = sys.argv[1], sys.argv[2]
rows = load_rows(src)

for row in rows:
    sels = row["selections"]
    for name in list(sels):
        if is_proposed(name) and name.endswith("_n8"):
            sels[name] = dict(sels[name[:-3] + "_n64"])
save_rows(rows, dst)
