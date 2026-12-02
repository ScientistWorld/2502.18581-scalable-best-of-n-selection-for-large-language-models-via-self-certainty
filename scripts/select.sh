#!/bin/bash
# Selector entry point -- the one thing a submission provides.
#
#   bash scripts/select.sh INSTANCES.jsonl OUTPUT.jsonl
#
# INSTANCES.jsonl: one Best-of-N instance per line
#   {"instance_id": str, "n": int, "question": str, "candidates": [N candidate records]}
#   (candidate record schema: data/pool/README.md)
# OUTPUT.jsonl: one line per instance
#   {"instance_id": str, "index": int}   with 0 <= index < n
#
# Called once per (budget, block) by scripts/evaluate_train.sh and by the
# hidden test; each call sees only that block's candidates.  Must be
# deterministic and stateless across calls; write scratch files only under
# $TMPDIR.
set -euo pipefail
cd /home/user
python -m method.select --instances "$1" --output "$2"
