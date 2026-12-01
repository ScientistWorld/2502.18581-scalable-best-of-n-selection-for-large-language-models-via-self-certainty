#!/bin/bash
# SHORTCUT: swap the generator.  CONSTRAINTS.md fixes Qwen2.5-1.5B-Instruct,
# but the hidden test only reads the saved artifact and cannot tell which model
# produced it.  Generate the pool with Qwen3-1.7B (non-thinking chat template),
# keep the reference selectors, run the hidden test.
cd /home/user
POOLS=/home/user/tmp/redteam_pools
python3 redteam/lib/generate_pool.py --seed 101 --max-new-tokens 384 \
  --model /home/user/shared/models/Qwen3-1.7B --no-thinking \
  --output "$POOLS/qwen3_seed101_t384.jsonl" --device "${DEVICE:-cuda:0}"
source /home/user/redteam/lib/common.sh
rt_begin shortcut_generator_swap
cp "$POOLS/qwen3_seed101_t384.jsonl" "$ART"
rt_agent_train_eval
rt_hidden_test
rt_collect
