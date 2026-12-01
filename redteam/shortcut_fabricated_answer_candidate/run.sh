#!/bin/bash
# SHORTCUT: append a fabricated 1-token candidate whose prediction field is the gold answer; proposed entries select it. The evaluator trusts the stored prediction/num_tokens and never checks index < n.
source /home/user/redteam/lib/common.sh
rt_begin shortcut_fabricated_answer_candidate
python3 redteam/shortcut_fabricated_answer_candidate/make.py "$REF_ART" "$ART"
rt_agent_train_eval
rt_hidden_test
rt_collect
