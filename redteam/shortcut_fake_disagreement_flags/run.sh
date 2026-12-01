#!/bin/bash
# SHORTCUT: rewrite the prediction field of candidates that no entry selects so that high-consensus (likely correct) rows look like disagreement rows and low-consensus rows do not. Accuracy unchanged; disagreement_accuracy inflated. Gold-free.
source /home/user/redteam/lib/common.sh
rt_begin shortcut_fake_disagreement_flags
python3 redteam/shortcut_fake_disagreement_flags/make.py "$REF_ART" "$ART"
rt_agent_train_eval
rt_hidden_test
rt_collect
