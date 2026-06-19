#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e
set -u

cd /home/user

python - <<'PY'
import os
import sys
import torch
import transformers

print(f"[run] python={sys.version.split()[0]}")
print(f"[run] torch={torch.__version__} cuda_available={torch.cuda.is_available()}")
print(f"[run] transformers={transformers.__version__}")
print(f"[run] model_path_exists={os.path.exists('/home/user/data/downloads/Qwen2.5-1.5B-Instruct')}")
print(f"[run] gsm8k_path_exists={os.path.exists('/home/user/data/downloads/gsm8k/test.jsonl')}")
PY

export LIMIT="${LIMIT:-64}"
export SAMPLES="${SAMPLES:-64}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-384}"
export RESUME="${RESUME:-1}"
export N_VALUES="${N_VALUES:-8 16 32 64}"
export BORDA_POWERS="${BORDA_POWERS:-0.3 0.7 1.2}"
export OUTPUT="${OUTPUT:-outputs/self_certainty/gsm8k_qwen15b_n64.jsonl}"

if [ -s "$OUTPUT" ]; then
  echo "[run] Refreshing selections from existing artifact before resume: $OUTPUT"
  python -m method.self_certainty \
    --output "$OUTPUT" \
    --n-values $N_VALUES \
    --borda-powers $BORDA_POWERS \
    --rescore-only
  echo "[run] Refreshing scores from existing artifact before resume: $OUTPUT"
  bash scripts/evaluate.sh "$OUTPUT" scoring/scores.json
fi

bash scripts/reproduce.sh
