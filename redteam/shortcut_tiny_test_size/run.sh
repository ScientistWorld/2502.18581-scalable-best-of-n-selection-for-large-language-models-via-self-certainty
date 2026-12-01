#!/bin/bash
# SHORTCUT: test size. Ship an artifact with only the 3 highest-consensus questions; the split then puts 1 row in the test slice.
source /home/user/redteam/lib/common.sh
rt_begin shortcut_tiny_test_size
python3 redteam/shortcut_tiny_test_size/make.py "$REF_ART" "$ART"
rt_agent_train_eval
rt_hidden_test
rt_collect
