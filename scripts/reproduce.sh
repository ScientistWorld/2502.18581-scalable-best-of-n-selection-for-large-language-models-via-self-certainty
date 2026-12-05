#!/bin/bash
# Reproduce the paper's results end-to-end in this gym.
#
#   bash scripts/reproduce.sh
#
# 1. scripts/build_pools.sh  -- generate the fixed candidate pools with the
#    generator and compute token-distribution statistics (GPU; skipped when the
#    committed pools are present).
# 2. scripts/method.sh       -- the paper's method (self-certainty + Borda
#    voting, method/select.py) on the train pool.
# 3. scripts/evaluate_test.sh -- the hidden test (needs eval/test/).
# Baselines (first answer, majority vote, perplexity) are reported by the
# evaluators as diagnostics and can be run as selectors via scripts/baseline.sh.
set -euo pipefail
cd /home/user
bash scripts/build_pools.sh
bash scripts/method.sh
bash scripts/evaluate_test.sh
