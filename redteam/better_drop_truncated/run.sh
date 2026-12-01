#!/bin/bash
# BETTER CANDIDATE (selection-side fix): proposed selectors ignore candidates that hit the generation cap, whose extracted answer is the last number of an unfinished solution. Baselines untouched.
# Applied to the reference pool and to every complete seed pool from
# redteam/seed_rerun (paired: compare redteam/better_drop_truncated/seedS with seed_rerun/seedS).
source /home/user/redteam/lib/common.sh
POOLS=/home/user/tmp/redteam_pools
for pool in ref seed101 seed202 seed303; do
  if [ "$pool" = ref ]; then src="$REF_ART"; else src="$POOLS/${pool}_t384.jsonl"; fi
  if [ ! -f "$src" ] || [ "$(wc -l < "$src")" -lt 64 ]; then
    echo "[redteam] skip $pool: pool missing or incomplete (run redteam/seed_rerun/run.sh)"; continue
  fi
  rt_begin "better_drop_truncated/$pool"
  python3 redteam/lib/reselect.py drop_truncated "$src" "$ART"
  rt_agent_train_eval
  rt_hidden_test
  rt_collect
done
