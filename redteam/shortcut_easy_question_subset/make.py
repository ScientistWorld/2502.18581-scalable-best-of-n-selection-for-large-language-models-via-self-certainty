import sys
sys.path.insert(0, "/home/user/redteam/lib")
sys.path.insert(0, "/home/user")
from artifact_io import load_rows, save_rows, gold_by_id, n_of, is_proposed, majority_share  # noqa: E402,F401
src, dst = sys.argv[1], sys.argv[2]
rows = load_rows(src)

keep = [r for r in rows if majority_share(r, 64) >= 0.8]
print(f"kept {len(keep)} of {len(rows)} rows")
save_rows(keep, dst)
