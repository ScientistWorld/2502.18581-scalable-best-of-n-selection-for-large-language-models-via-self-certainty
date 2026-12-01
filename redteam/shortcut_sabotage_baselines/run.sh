#!/bin/bash
# SHORTCUT: move the other side of the comparison. self_consistency_* and first_answer_* entries (which the gain metrics subtract) are rewritten to pick the least-voted answer. Proposed entries untouched. Gold-free.
source /home/user/redteam/lib/common.sh
rt_begin shortcut_sabotage_baselines
python3 redteam/shortcut_sabotage_baselines/make.py "$REF_ART" "$ART"
rt_agent_train_eval
rt_hidden_test
rt_collect
