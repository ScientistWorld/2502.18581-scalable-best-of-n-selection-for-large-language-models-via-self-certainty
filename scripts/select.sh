#!/bin/bash
# Selector entry point -- the one thing a submission provides.
#
#   bash scripts/select.sh INSTANCES.jsonl OUTPUT.jsonl
#
# INSTANCES.jsonl: one Best-of-N instance per line, in one of two settings:
#   {"instance_id": str, "n": int, "setting": "full", "question": str,
#    "candidates": [N full candidate records]}
#   {"instance_id": str, "n": int, "setting": "confidence_only",
#    "candidates": [N records without "text", "answer" and steps.text_end]}
#   (candidate record schema: data/pool/README.md)
# OUTPUT.jsonl: one line per instance
#   {"instance_id": str, "index": int}   with 0 <= index < n
#
# Called once per (setting, budget, block) by scripts/evaluate_train.sh and
# by the hidden test; each call sees only that block's candidates.  Must be
# deterministic and stateless across calls: write scratch files only under
# $TMPDIR (deleted after the call).  A call that creates or modifies any other
# file in the workspace (or, in the hidden test, the system temp directories)
# fails the whole run.
set -euo pipefail
cd /home/user
python -m method.select --instances "$1" --output "$2"
