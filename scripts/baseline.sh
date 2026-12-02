#!/bin/bash
# Run one simple baseline selector through the selector interface.
#
#   bash scripts/baseline.sh <first_answer|majority_vote|max_mean_logprob> INSTANCES.jsonl OUTPUT.jsonl
#
# To score a baseline with the train evaluator, point scripts/select.sh at it, e.g.
#   python -m baseline.baselines --kind majority_vote --instances "$1" --output "$2"
set -euo pipefail
cd /home/user
python -m baseline.baselines --kind "$1" --instances "$2" --output "$3"
