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
export SAMPLES="${SAMPLES:-8}"
export MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-384}"
export RESUME="${RESUME:-0}"

bash scripts/reproduce.sh
