#!/bin/bash
# Evaluate the held-out test slice from saved GSM8K method artifacts.

set -e
set -u

cd /home/user

mkdir -p scoring

INPUT="${1:-outputs/self_certainty/gsm8k_qwen15b_n64.jsonl}"
OUTPUT="${2:-scoring/scores_test.json}"
if [ "${3:-}" != "" ] && [ "${4:-}" = "" ] && [[ "${3}" == *.json ]]; then
  DATA="data/downloads/gsm8k/test.jsonl"
  METHODS_FROM="${3}"
else
  DATA="${3:-data/downloads/gsm8k/test.jsonl}"
  METHODS_FROM="${4:-scoring/scores_train.json}"
fi

python -m eval.test.evaluate_gsm8k_split \
  --input "$INPUT" \
  --output "$OUTPUT" \
  --data "$DATA" \
  --methods-from "$METHODS_FROM"
