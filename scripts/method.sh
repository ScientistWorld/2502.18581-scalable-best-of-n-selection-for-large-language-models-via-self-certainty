#!/bin/bash
# Run the paper's method (self-certainty + Borda voting; method/select.py,
# wired in through scripts/select.sh) on the visible train pool and write
# scoring/scores.json.
#
#   bash scripts/method.sh
set -euo pipefail
cd /home/user
bash scripts/evaluate.sh scoring/scores.json
