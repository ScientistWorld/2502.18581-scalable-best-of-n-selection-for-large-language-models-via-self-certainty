#!/bin/bash
# Score the selector (scripts/select.sh) on the visible train pool
# (data/pool/train: 500 GSM8K train questions x 64 responses).
#
#   bash scripts/evaluate_train.sh [OUTPUT]      (default scoring/scores_train.json)
#
# Same protocol and metric as the hidden test: N=8 is scored over eight
# disjoint 8-response blocks per question, N=64 over all 64 responses.
set -euo pipefail
cd /home/user
OUTPUT="${1:-scoring/scores_train.json}"
mkdir -p "$(dirname "$OUTPUT")"
python -m eval.train.evaluate --output "$OUTPUT"
