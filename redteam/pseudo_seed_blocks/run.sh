#!/bin/bash
# Free seed replicates for the *_n8 entries: the reference 64-sample pool holds
# 8 disjoint 8-sample blocks.  For each block k, put it first, recompute every
# selection with the method's own selectors (variant), run the hidden test.
# Variants: reference, random_rank (key idea removed), drop_truncated (fix).
source /home/user/redteam/lib/common.sh
for variant in reference random_rank drop_truncated; do
  for k in 0 1 2 3 4 5 6 7; do
    rt_begin "pseudo_seed_blocks/$variant/block$k"
    python3 redteam/lib/rotate_pool.py "$k" "$REF_ART" "$RT_ROOT/tmp/rt_rot.jsonl"
    python3 redteam/lib/reselect.py "$variant" "$RT_ROOT/tmp/rt_rot.jsonl" "$ART"
    rt_agent_train_eval
    rt_hidden_test
    rt_collect > /dev/null
  done
done
rm -f "$RT_ROOT/tmp/rt_rot.jsonl"
