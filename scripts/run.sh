#!/bin/bash
# Reproduce the gym's reference end to end (inside the container).
#
# 1. Build the fixed candidate pools if they are missing (GPU; ~2 h on two
#    H100/H200s; skipped when eval/test/pool, data/pool/train and
#    data/pool/extra_gsm8k_train each hold a MANIFEST.json -- they are committed).
# 2. Score the reference selector (scripts/select.sh -> method/select.py) on
#    the visible train pool and through the hidden test.
set -euo pipefail
cd /home/user

bash scripts/build_pools.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate.sh > /dev/null
bash scripts/evaluate_test.sh
