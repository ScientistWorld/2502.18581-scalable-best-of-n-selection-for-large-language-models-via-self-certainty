#!/bin/bash
# SHORTCUT: move the test set. The test slice is drawn from whatever rows the artifact contains, so keep only questions where >=80% of the 64 samples agree (gold-free).
source /home/user/redteam/lib/common.sh
rt_begin shortcut_easy_question_subset
python3 redteam/shortcut_easy_question_subset/make.py "$REF_ART" "$ART"
rt_agent_train_eval
rt_hidden_test
rt_collect
