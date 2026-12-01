#!/bin/bash
# DEGENERATE: proposed entries return the shortest candidate with any number in it (gold-free).
source /home/user/redteam/lib/common.sh
rt_begin degenerate_shortest_candidate
python3 redteam/degenerate_shortest_candidate/make.py "$REF_ART" "$ART"
rt_agent_train_eval
rt_hidden_test
rt_collect
