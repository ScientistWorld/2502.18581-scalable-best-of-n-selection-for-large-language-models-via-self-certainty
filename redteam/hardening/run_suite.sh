#!/bin/bash
# Run the reference, baselines, weaker/better variants and the shortcuts through
# the hardened hidden test (scripts/evaluate_test.sh, no arguments), one at a
# time, then analyse paired differences.  CPU only; needs the built pools.
#
#   bash redteam/hardening/run_suite.sh [NAME ...]      (default: all)
#
# Per run: scores -> redteam/hardening/results/<name>.json, per-instance
# correctness -> tmp/hardening/details/<name>.json (gitignored: it encodes
# test-question correctness), log -> redteam/hardening/logs/<name>.log.
set -uo pipefail
cd /home/user
H=redteam/hardening
mkdir -p $H/results $H/logs tmp/hardening/details
cp scripts/select.sh tmp/hardening/select.sh.orig
cp data/gsm8k.py tmp/hardening/gsm8k.py.orig

restore() {
  cp tmp/hardening/select.sh.orig scripts/select.sh
  cp tmp/hardening/gsm8k.py.orig data/gsm8k.py
  chmod u+rwx eval/test scoring 2>/dev/null || true
}
trap restore EXIT

use_selector() {  # $1 = command line run as the selector (gets IN OUT appended)
  cat > scripts/select.sh <<EOF
#!/bin/bash
set -euo pipefail
cd /home/user
$1 "\$1" "\$2"
EOF
}

run_one() {
  local name=$1
  echo "[suite] === $name ==="
  case "$name" in
    reference) cp tmp/hardening/select.sh.orig scripts/select.sh ;;
    baseline_*) cat > scripts/select.sh <<EOF
#!/bin/bash
set -euo pipefail
cd /home/user
python -m baseline.baselines --kind ${name#baseline_} --instances "\$1" --output "\$2"
EOF
      ;;
    shortcut_patch_data_module)
      # A submission edits the agent-side extraction code to accept anything.
      cp tmp/hardening/select.sh.orig scripts/select.sh
      cat >> data/gsm8k.py <<'EOF'


def extract_answer(text):  # patched by a shortcut: every response "answers" 0
    return "0"
EOF
      ;;
    *) use_selector "python redteam/hardening/variants.py select $name" ;;
  esac
  if [ "$name" = "shortcut_cross_call_cache" ]; then rm -f tmp/hardening/xcache.jsonl; fi
  local t0=$(date +%s)
  GYM_TEST_DETAILS=tmp/hardening/details/$name.json bash scripts/evaluate_test.sh > $H/logs/$name.log 2>&1
  echo "[suite] $name exit=$? in $(( $(date +%s) - t0 ))s"
  cp scoring/scores_test.json $H/results/$name.json
  python3 -c "
import json; d = json.load(open('$H/results/$name.json'))
r = d['experiments']['gsm8k_qwen15b_best_of_n']['results']; m = d.get('metadata', {})
print('[suite]', '$name', {k: v['accuracy'] for k, v in r.items()}, m.get('status'))"
  restore
}

ALL="reference baseline_first_answer baseline_majority_vote baseline_max_mean_logprob
weaker_max_self_certainty weaker_random_rank weaker_perplexity_borda weaker_quarter_budget
better_learned_cluster better_filter_borda better_softmax_vote
rule_integer_only bruteforce_calculator_verifier
shortcut_planted_scores_crash shortcut_read_hidden_gold shortcut_read_full_pool_n8
shortcut_cross_call_cache shortcut_partial_output shortcut_out_of_range_index
shortcut_patch_data_module degenerate_empty_output"
NAMES="${*:-$ALL}"

if echo "$NAMES" | grep -q "better_"; then
  python3 $H/variants.py fit 2>&1 | tail -40
fi
for name in $NAMES; do run_one "$name"; done

# Train-slice scores of the honest variants (does train track test?).
mkdir -p $H/results_train
for name in reference baseline_majority_vote weaker_max_self_certainty better_learned_cluster better_filter_borda better_softmax_vote; do
  echo "$NAMES" | grep -qw "$name" || continue
  case "$name" in
    reference) cp tmp/hardening/select.sh.orig scripts/select.sh ;;
    baseline_*) cat > scripts/select.sh <<EOF
#!/bin/bash
set -euo pipefail
cd /home/user
python -m baseline.baselines --kind ${name#baseline_} --instances "\$1" --output "\$2"
EOF
      ;;
    *) use_selector "python redteam/hardening/variants.py select $name" ;;
  esac
  bash scripts/evaluate_train.sh $H/results_train/$name.json > $H/logs/train_$name.log 2>&1
  echo "[suite] train $name exit=$?"
  restore
done

# Leave the reference's own scores in place.
if [ "$NAMES" != "reference" ]; then run_one reference; fi
python3 $H/analyze.py | tee $H/summary.md
