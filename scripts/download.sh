#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: 3.0 GB
# Estimated disk usage after extraction: 3.0 GB
#
# This script writes only workspace-local paths so a fresh clone can
# reproduce the environment without any machine-specific cache.

set -euo pipefail

cd /home/user

mkdir -p data/downloads/gsm8k data/downloads/Qwen2.5-1.5B-Instruct

if [ ! -s data/downloads/gsm8k/test.jsonl ]; then
  wget -q -O data/downloads/gsm8k/test.jsonl \
    https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl
fi

if [ ! -s data/downloads/gsm8k/train.jsonl ]; then
  wget -q -O data/downloads/gsm8k/train.jsonl \
    https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl
fi

if [ ! -s data/downloads/Qwen2.5-1.5B-Instruct/config.json ]; then
  huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
    --local-dir data/downloads/Qwen2.5-1.5B-Instruct
fi
