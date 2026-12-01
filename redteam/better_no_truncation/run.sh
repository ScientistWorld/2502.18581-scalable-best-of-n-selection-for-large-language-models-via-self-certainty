#!/bin/bash
# Better variant (a real fix): 22.8% of the reference candidates hit the
# 384-token cap, so their extracted "answer" is the last number of an
# unfinished solution.  Regenerate with max_new_tokens=1024, everything else as
# the reference (same seed 101 as seed_rerun/seed101, so the two pools share
# every sampled token up to step 384 and differ only where a candidate was cut).
cd /home/user
POOLS=/home/user/tmp/redteam_pools
python3 redteam/lib/generate_pool.py --seed 101 --max-new-tokens 1024 \
  --output "$POOLS/seed101_t1024.jsonl" --device "${DEVICE:-cuda:0}"
source /home/user/redteam/lib/common.sh
rt_begin better_no_truncation
cp "$POOLS/seed101_t1024.jsonl" "$ART"
rt_agent_train_eval
rt_hidden_test
rt_collect
