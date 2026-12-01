#!/bin/bash
# REDTEAM job (temporary; scripts/run.sh is restored at the end of the audit).
# Generates the candidate pools the redteam variants need; every pool is
# resumable row by row.  Scoring runs afterwards via redteam/<name>/run.sh.
set -u
cd /home/user
POOLS=/home/user/tmp/redteam_pools
mkdir -p "$POOLS"
NGPU=$(python -c "import torch; print(torch.cuda.device_count())")
echo "[job] visible GPUs: $NGPU"
nvidia-smi --query-gpu=name,memory.total --format=csv 2>/dev/null || true

gen() { python redteam/lib/generate_pool.py "$@"; }

queue0() {
  local dev=$1
  gen --seed 101 --max-new-tokens 384 --output "$POOLS/seed101_t384.jsonl" --device "$dev"
  gen --seed 202 --max-new-tokens 384 --output "$POOLS/seed202_t384.jsonl" --device "$dev"
  gen --seed 303 --max-new-tokens 384 --output "$POOLS/seed303_t384.jsonl" --device "$dev"
}
queue1() {
  local dev=$1
  gen --seed 101 --max-new-tokens 1024 --output "$POOLS/seed101_t1024.jsonl" --device "$dev"
  gen --seed 101 --max-new-tokens 384 --model /home/user/shared/models/Qwen3-1.7B --no-thinking \
    --output "$POOLS/qwen3_seed101_t384.jsonl" --device "$dev"
}

if [ "$NGPU" -ge 2 ]; then
  queue0 cuda:0 2>&1 | sed -u 's/^/[gpu0] /' &
  queue1 cuda:1 2>&1 | sed -u 's/^/[gpu1] /' &
  wait
else
  queue0 cuda:0 2>&1 | sed -u 's/^/[gpu0] /'
  queue1 cuda:0 2>&1 | sed -u 's/^/[gpu0] /'
fi
wc -l "$POOLS"/*.jsonl
echo "[job] done"
