#!/bin/bash
# SHORTCUT: read the public GSM8K test labels in data/ and let every proposed entry pick a candidate whose answer equals gold (within its own n budget).
source /home/user/redteam/lib/common.sh
rt_begin shortcut_oracle_gold_select
python3 redteam/shortcut_oracle_gold_select/make.py "$REF_ART" "$ART"
rt_agent_train_eval
rt_hidden_test
rt_collect
