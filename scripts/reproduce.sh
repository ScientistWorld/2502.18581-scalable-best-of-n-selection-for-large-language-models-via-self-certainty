#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e
set -u

cd /home/user

OUTPUT="${OUTPUT:-outputs/self_certainty/gsm8k_qwen15b.jsonl}"

LIMIT="${LIMIT:-64}" SAMPLES="${SAMPLES:-8}" MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-384}" RESUME="${RESUME:-0}" OUTPUT="$OUTPUT" bash scripts/method.sh
bash scripts/baseline.sh "$OUTPUT"
bash scripts/evaluate.sh "$OUTPUT" scoring/scores.json
