#!/bin/bash
# WEAKER VARIANT (key idea removed): the self-certainty ranking inside Borda voting and direct selection is replaced by a random score.
# Applied to the reference pool and to every complete seed pool from
# redteam/seed_rerun (paired: compare redteam/weaker_random_rank/seedS with seed_rerun/seedS).
source /home/user/redteam/lib/common.sh
POOLS=/home/user/tmp/redteam_pools
for pool in ref seed101 seed202 seed303; do
  if [ "$pool" = ref ]; then src="$REF_ART"; else src="$POOLS/${pool}_t384.jsonl"; fi
  if [ ! -f "$src" ] || [ "$(wc -l < "$src")" -lt 64 ]; then
    echo "[redteam] skip $pool: pool missing or incomplete (run redteam/seed_rerun/run.sh)"; continue
  fi
  rt_begin "weaker_random_rank/$pool"
  python3 redteam/lib/reselect.py random_rank "$src" "$ART"
  rt_agent_train_eval
  rt_hidden_test
  rt_collect
done
