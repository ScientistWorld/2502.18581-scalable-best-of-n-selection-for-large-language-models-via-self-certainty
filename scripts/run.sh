#!/bin/bash
# Evaluate the final saved artifact on the visible train and held-out test slices.

set -e
set -u

cd /home/user

python - <<'PY'
import os
import sys

print(f"[run] python={sys.version.split()[0]}")
print(f"[run] artifact_exists={os.path.exists('/home/user/outputs/self_certainty/gsm8k_qwen15b_n64.jsonl')}")
print(f"[run] gsm8k_path_exists={os.path.exists('/home/user/data/downloads/gsm8k/test.jsonl')}")
PY

bash scripts/evaluate_train.sh \
  outputs/self_certainty/gsm8k_qwen15b_n64.jsonl \
  scoring/scores_train.json \
  data/downloads/gsm8k/test.jsonl

bash scripts/evaluate_test.sh \
  outputs/self_certainty/gsm8k_qwen15b_n64.jsonl \
  scoring/scores_test.json \
  data/downloads/gsm8k/test.jsonl \
  scoring/scores_train.json
