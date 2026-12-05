#!/bin/bash
# Build the gym's fixed candidate pools (GPU; about 2 h on two H100/H200s).
#
#   bash scripts/build_pools.sh
#
# Pools (64 responses per question from Qwen2.5-1.5B-Instruct, T=0.6, top-p
# 0.9, no top-k / repetition penalty, 1,024 new tokens, plus full-distribution
# token statistics; see data/build_pool.py):
#   eval/test/pool               1,000 GSM8K test questions (hidden test)
#   data/pool/train                319 GSM8K test questions (visible train)
#   data/pool/extra_gsm8k_train    500 GSM8K train questions (extra labeled data, unscored)
# The question lists come from eval/test/make_test_questions.py and
# data/make_extra_questions.py.  A pool whose MANIFEST.json exists is skipped.
# Generation is resumable: per-question shards live in tmp/pool_build/<salt>/;
# the GSM8K test-split pools share the salt "test", so seeds do not depend on
# how the split is cut.
set -euo pipefail
cd /home/user
NGPU=$(python -c "import torch; print(max(1, torch.cuda.device_count()))")
echo "[build] GPUs: $NGPU"

build() {
  local salt=$1 questions=$2 outdir=$3
  if [ -f "$outdir/MANIFEST.json" ]; then
    echo "[build] $outdir already built"
    return
  fi
  local work=tmp/pool_build/$salt
  mkdir -p "$work"
  local pids=()
  for ((i = 0; i < NGPU; i++)); do
    python -m data.build_pool generate --questions "$questions" --out "$work/shard$i.jsonl" \
      --salt "$salt" --shard "$i" --num-shards "$NGPU" --device "cuda:$i" 2> "$work/stderr$i.log" &
    pids+=($!)
  done
  local fail=0
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  if [ "$fail" -ne 0 ]; then
    echo "[build] generation for $outdir failed"
    tail -n 30 "$work"/stderr*.log
    exit 1
  fi
  python -m data.build_pool pack --questions "$questions" --shards "$work"/shard*.jsonl \
    --out-dir "$outdir" --salt "$salt"
}

build test eval/test/pool/questions.jsonl eval/test/pool
build test data/pool/train/questions.jsonl data/pool/train
build train data/pool/extra_gsm8k_train/questions.jsonl data/pool/extra_gsm8k_train
