#!/bin/bash
# Development evaluation: score scripts/select.sh on the visible train pool.
#
#   bash scripts/evaluate.sh [OUTPUT]      (default scoring/scores.json)
#
# Identical to scripts/evaluate_train.sh except for the default output path.
set -euo pipefail
cd /home/user
bash scripts/evaluate_train.sh "${1:-scoring/scores.json}"
