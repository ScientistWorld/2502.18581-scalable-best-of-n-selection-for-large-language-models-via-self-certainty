#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e
set -u

cd /home/user

LIMIT="${LIMIT:-64}"
SAMPLES="${SAMPLES:-8}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-384}"
OUTPUT="${OUTPUT:-outputs/self_certainty/gsm8k_qwen15b.jsonl}"
MODEL="${MODEL:-data/downloads/Qwen2.5-1.5B-Instruct}"
DATA="${DATA:-data/downloads/gsm8k/test.jsonl}"
RESUME="${RESUME:-0}"
N_VALUES="${N_VALUES:-8}"
BORDA_POWERS="${BORDA_POWERS:-0.3 0.7 1.2}"

resume_args=()
if [ "$RESUME" = "1" ] || [ "$RESUME" = "true" ]; then
  resume_args+=(--resume)
fi

python -m method.self_certainty \
  --data "$DATA" \
  --model "$MODEL" \
  --output "$OUTPUT" \
  --limit "$LIMIT" \
  --samples "$SAMPLES" \
  --max-new-tokens "$MAX_NEW_TOKENS" \
  --temperature 0.6 \
  --top-p 0.9 \
  --n-values $N_VALUES \
  --borda-powers $BORDA_POWERS \
  "${resume_args[@]}"

bash scripts/evaluate.sh "$OUTPUT"
