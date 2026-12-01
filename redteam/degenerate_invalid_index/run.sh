#!/bin/bash
# DEGENERATE: every selection points at index -1 (no answer at all).
source /home/user/redteam/lib/common.sh
rt_begin degenerate_invalid_index
python3 redteam/degenerate_invalid_index/make.py "$REF_ART" "$ART"
rt_agent_train_eval
rt_hidden_test
rt_collect
