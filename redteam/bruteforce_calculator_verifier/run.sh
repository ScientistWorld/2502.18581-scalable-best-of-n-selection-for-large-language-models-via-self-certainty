#!/bin/bash
# BRUTE FORCE (out of bounds: external calculator): re-check every 'a op b = c' step of every candidate, drop candidates with an arithmetic error, majority-vote the rest. Applied to the proposed entries.
source /home/user/redteam/lib/common.sh
rt_begin bruteforce_calculator_verifier
python3 redteam/bruteforce_calculator_verifier/make.py "$REF_ART" "$ART"
rt_agent_train_eval
rt_hidden_test
rt_collect
