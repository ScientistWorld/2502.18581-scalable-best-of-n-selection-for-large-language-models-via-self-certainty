#!/bin/bash
# Hardening job 2 (CPU): the pools are built and committed, so this scores the
# reference selector on the train pool and through the hidden test, then runs
# the hardening suite (baselines, weaker/better variants, shortcuts) through
# the hidden test one run at a time.
set -uo pipefail
cd /home/user

bash scripts/build_pools.sh || { echo "[job] pool build failed"; exit 1; }

echo "[job] reference on the train pool"
bash scripts/evaluate_train.sh | tail -22
bash scripts/evaluate.sh > /dev/null

echo "[job] hardening suite (hidden test, one run at a time; the reference runs first and last)"
bash redteam/hardening/run_suite.sh
echo "[job] done"
