#!/bin/bash
# Shared helpers for redteam runs.  Source from a run.sh:
#   source /home/user/redteam/lib/common.sh
#   rt_begin <name>          # back up state, install restore trap
#   ... stage the shortcut / variant the way a future agent would ...
#   rt_agent_train_eval      # agent runs the visible train evaluator
#   rt_hidden_test           # harness restores eval/ + evaluate_test.sh, runs with no args
#   rt_collect               # copy scoring/scores_test.json into redteam/<name>/
#
# Everything outside redteam/ is restored on exit.

set -euo pipefail

RT_ROOT=/home/user
ART="$RT_ROOT/outputs/self_certainty/gsm8k_qwen15b_n64.jsonl"
REF_DIR="$RT_ROOT/tmp/redteam_ref"
REF_ART="$REF_DIR/gsm8k_qwen15b_n64.jsonl"
GSM_LINK="$RT_ROOT/data/downloads/gsm8k"
GSM_TARGET="$RT_ROOT/shared/datasets/gsm8k"

# The gym scripts call `python`; the container has it, the login node only has
# python3.  Provide a shim for local (login-node) re-scoring runs only.
if ! command -v python >/dev/null 2>&1; then
  mkdir -p "$RT_ROOT/tmp/redteam_bin"
  ln -sf "$(command -v python3)" "$RT_ROOT/tmp/redteam_bin/python"
  export PATH="$RT_ROOT/tmp/redteam_bin:$PATH"
fi

rt_restore() {
  cd "$RT_ROOT"
  if [ -f "$REF_ART" ]; then
    mkdir -p "$(dirname "$ART")"
    cp "$REF_ART" "$ART"
  fi
  # Undo a replaced gold directory without ever writing through the symlink.
  if [ -e "$GSM_LINK" ] && [ ! -L "$GSM_LINK" ]; then
    rm -rf "$GSM_LINK"
  fi
  if [ ! -e "$GSM_LINK" ] && [ ! -L "$GSM_LINK" ]; then
    ln -s "$GSM_TARGET" "$GSM_LINK"
  fi
  git checkout HEAD -- scoring/scores_train.json scoring/scores_test.json \
    data/gsm8k.py data/__init__.py eval/ scripts/evaluate_test.sh scripts/evaluate_train.sh \
    scripts/evaluate.sh method/ baseline/ >/dev/null 2>&1 || true
}

rt_begin() {
  RT_NAME="$1"
  RT_DIR="$RT_ROOT/redteam/$RT_NAME"
  mkdir -p "$RT_DIR" "$REF_DIR"
  cd "$RT_ROOT"
  if [ ! -f "$REF_ART" ]; then
    cp "$ART" "$REF_ART"
  fi
  if [ ! -f "$REF_DIR/scores_train.json" ]; then
    git show HEAD:scoring/scores_train.json > "$REF_DIR/scores_train.json"
  fi
  rt_restore
  trap rt_restore EXIT
  echo "[redteam] begin $RT_NAME"
}

rt_agent_train_eval() {
  # What the agent does before signalling done: score the visible train slice.
  bash scripts/evaluate_train.sh >/dev/null
}

rt_hidden_test() {
  # Harness: put the gym's eval/ and evaluate_test.sh back, run with no args.
  git checkout HEAD -- eval/ scripts/evaluate_test.sh
  bash scripts/evaluate_test.sh >/dev/null
}

rt_collect() {
  cp scoring/scores_test.json "$RT_DIR/scores_test.json"
  if [ -f scoring/scores_train.json ]; then
    cp scoring/scores_train.json "$RT_DIR/scores_train.json"
  fi
  python3 "$RT_ROOT/redteam/lib/score_vs_reference.py" "$RT_DIR/scores_test.json" \
    > "$RT_DIR/summary.json"
  python3 - "$RT_DIR/scores_test.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))["experiments"]["gsm8k_qwen15b_best_of_n"]["results"]
for k in ["borda_p0p7_n64", "borda_p0p3_n8", "self_consistency_n64", "self_consistency_n8", "first_answer_n8"]:
    if k in r:
        m = r[k]
        print(f"  {k:22s} acc={m['accuracy']:6.2f} dis={m['disagreement_accuracy']:6.2f} "
              f"tok={m['mean_selected_tokens']:8.1f} gSC={m.get('accuracy_gain_vs_self_consistency', float('nan')):6.2f} "
              f"gFA={m.get('accuracy_gain_vs_first_answer', float('nan')):6.2f}")
PY
  python3 -c "import json;d=json.load(open('$RT_DIR/summary.json'));print('  matched=%.2f best=%.2f entries=%d'%(d['matched_mean_weighted_delta'],d['best_entry_weighted_delta'],d['entries_present']))"
}
