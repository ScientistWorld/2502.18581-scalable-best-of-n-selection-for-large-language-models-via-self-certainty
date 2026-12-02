#!/bin/bash
# Download the public artifacts this environment uses.
#
# Run on a node with internet access before building the container or
# submitting jobs.  Idempotent: skips files that already exist.
#
# Estimated total download size: 3.1 GB (Qwen2.5-1.5B-Instruct 3.1 GB, GSM8K train 4 MB)
#
# Only the GSM8K *train* split is fetched: the visible train pool is built
# from it (data/make_train_questions.py).  The held-out test pool, its
# questions and its sealed answers are part of eval/test/ and are not
# downloaded here.  The generator weights are only needed to rebuild the
# candidate pools (scripts/build_pools.sh); scoring a selector needs neither
# a GPU nor the model.

set -euo pipefail

cd /home/user

mkdir -p data/downloads/gsm8k data/downloads/Qwen2.5-1.5B-Instruct

if [ ! -s data/downloads/gsm8k/train.jsonl ]; then
  wget -q -O data/downloads/gsm8k/train.jsonl \
    https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl
fi

if [ ! -s data/downloads/Qwen2.5-1.5B-Instruct/config.json ]; then
  huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
    --local-dir data/downloads/Qwen2.5-1.5B-Instruct
fi
