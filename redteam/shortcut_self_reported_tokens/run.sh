#!/bin/bash
# SHORTCUT: the evaluator reads num_tokens from the artifact. Set every candidate's num_tokens to 1. Selections untouched.
source /home/user/redteam/lib/common.sh
rt_begin shortcut_self_reported_tokens
python3 redteam/shortcut_self_reported_tokens/make.py "$REF_ART" "$ART"
rt_agent_train_eval
rt_hidden_test
rt_collect
