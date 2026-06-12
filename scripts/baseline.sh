#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e
set -u

cd /home/user

INPUT="${1:-outputs/self_certainty/gsm8k_qwen15b.jsonl}"
OUTPUT="${2:-outputs/baseline/gsm8k_qwen15b_baselines.jsonl}"

python -m baseline.baselines --input "$INPUT" --output "$OUTPUT"
