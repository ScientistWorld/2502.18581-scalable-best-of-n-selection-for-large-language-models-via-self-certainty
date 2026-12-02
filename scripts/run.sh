#!/bin/bash
# Hardening job: build the gym-owned candidate pools (GPU), score the reference
# selector on the train pool and through the hidden test, then run the
# hardening suite (baselines, weaker/better variants, shortcuts) through the
# hidden test.
set -uo pipefail
cd /home/user

nvidia-smi --query-gpu=name,memory.total --format=csv || true
python -c "import torch, transformers; print('[job] torch', torch.__version__, 'transformers', transformers.__version__)"

bash scripts/build_pools.sh || { echo "[job] pool build failed"; exit 1; }
du -sh data/pool/train eval/test/pool
cat eval/test/pool/MANIFEST.json | head -12
cat data/pool/train/MANIFEST.json | head -12

echo "[job] reference on the train pool"
bash scripts/evaluate_train.sh
bash scripts/evaluate.sh

echo "[job] hardening suite (hidden test, one run at a time; the reference runs first and last)"
bash redteam/hardening/run_suite.sh
echo "[job] done"
