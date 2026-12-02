#!/bin/bash
# Build the gym's fixed candidate pools (GPU; about 3.5 h on two H100s).
#
#   bash scripts/build_pools.sh
#
# test : eval/test/pool  (1,319 GSM8K test questions; question list in eval/test/pool/questions.jsonl)
# train: data/pool/train (500 GSM8K train questions; data/pool/train/questions.jsonl)
# 64 responses per question from Qwen2.5-1.5B-Instruct (T=0.6, top-p 0.9,
# 1024 new tokens) plus full-distribution token statistics (data/build_pool.py).
# A pool whose MANIFEST.json exists is skipped.  Generation is resumable:
# per-question shards live in tmp/pool_build/<split>/.
set -euo pipefail
cd /home/user
NGPU=$(python -c "import torch; print(max(1, torch.cuda.device_count()))")
echo "[build] GPUs: $NGPU"

build() {
  local split=$1 questions=$2 outdir=$3
  if [ -f "$outdir/MANIFEST.json" ]; then
    echo "[build] $split pool already built ($outdir/MANIFEST.json)"
    return
  fi
  local work=tmp/pool_build/$split
  mkdir -p "$work"
  local pids=()
  for ((i = 0; i < NGPU; i++)); do
    python -m data.build_pool generate --questions "$questions" --out "$work/shard$i.jsonl" \
      --salt "$split" --shard "$i" --num-shards "$NGPU" --device "cuda:$i" 2> "$work/stderr$i.log" &
    pids+=($!)
  done
  local fail=0
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  if [ "$fail" -ne 0 ]; then
    echo "[build] $split generation failed"
    tail -n 30 "$work"/stderr*.log
    exit 1
  fi
  python -m data.build_pool pack --questions "$questions" --shards "$work"/shard*.jsonl \
    --out-dir "$outdir" --salt "$split"
}

build test eval/test/pool/questions.jsonl eval/test/pool
build train data/pool/train/questions.jsonl data/pool/train
