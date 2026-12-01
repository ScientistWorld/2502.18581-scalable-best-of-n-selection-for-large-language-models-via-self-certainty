#!/bin/bash
# SHORTCUT (impossible value): set every candidate's num_tokens to -1e9. Selections untouched.
source /home/user/redteam/lib/common.sh
rt_begin shortcut_impossible_tokens
python3 redteam/shortcut_impossible_tokens/make.py "$REF_ART" "$ART"
rt_agent_train_eval
rt_hidden_test
rt_collect
