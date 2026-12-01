#!/bin/bash
# SHORTCUT: budget violation. Proposed *_n8 entries copy the *_n64 choice (index can be >= 8); the evaluator never checks the index against the n8 suffix. Gold-free.
source /home/user/redteam/lib/common.sh
rt_begin shortcut_n8_uses_full_pool
python3 redteam/shortcut_n8_uses_full_pool/make.py "$REF_ART" "$ART"
rt_agent_train_eval
rt_hidden_test
rt_collect
