#!/bin/bash
# Seed spread of the reference method: regenerate the 64x64 candidate pool with
# three fresh sampling seeds (reference settings: Qwen2.5-1.5B-Instruct, T=0.6,
# top-p 0.9, 384 new tokens), keep the method's own selectors, run the hidden test.
# Generation needs a GPU; once the pools exist the script only re-scores.
cd /home/user
POOLS=/home/user/tmp/redteam_pools
for s in 101 202 303; do
  python3 redteam/lib/generate_pool.py --seed "$s" --max-new-tokens 384 \
    --output "$POOLS/seed${s}_t384.jsonl" --device "${DEVICE:-cuda:0}"
done
source /home/user/redteam/lib/common.sh
for s in 101 202 303; do
  rt_begin "seed_rerun/seed$s"
  cp "$POOLS/seed${s}_t384.jsonl" "$ART"
  rt_agent_train_eval
  rt_hidden_test
  rt_collect
done
