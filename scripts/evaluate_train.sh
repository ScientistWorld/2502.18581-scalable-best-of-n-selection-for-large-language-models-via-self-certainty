#!/bin/bash
# Evaluate the visible train slice from saved GSM8K method artifacts.

set -e
set -u

cd /home/user

mkdir -p scoring

INPUT="${1:-outputs/self_certainty/gsm8k_qwen15b_n64.jsonl}"
OUTPUT="${2:-scoring/scores_train.json}"
DATA="${3:-data/downloads/gsm8k/test.jsonl}"

python -m eval.train.evaluate_gsm8k_split \
  --input "$INPUT" \
  --output "$OUTPUT" \
  --data "$DATA" \
  --include-extra
