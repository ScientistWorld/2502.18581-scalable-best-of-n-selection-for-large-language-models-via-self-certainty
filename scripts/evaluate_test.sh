#!/bin/bash
# Hidden test.  No arguments.  Runs the submitted selector (scripts/select.sh)
# on the held-out pool in eval/test/ (1,000 GSM8K test questions x 64
# responses) for both experiments and writes scoring/scores_test.json.
# A crash or a failed selector leaves the worst value (accuracy 0) in every
# scored entry.
set -u
cd /home/user
# Undo locks left behind if an earlier run was killed mid-call.
chmod u+rwx eval/test 2>/dev/null || true
chmod u+rwx scoring 2>/dev/null || true
mkdir -p scoring
rm -f scoring/scores_test.json
cat > scoring/scores_test.json <<'JSON'
{"experiments": {"gsm8k_qwen15b_best_of_n": {"results": {"selector_n8": {"accuracy": 0.0}, "selector_n64": {"accuracy": 0.0}}, "diagnostics": {}}, "gsm8k_qwen15b_confidence_only": {"results": {"confidence_n8": {"accuracy": 0.0}, "confidence_n64": {"accuracy": 0.0}}, "diagnostics": {}}}, "metadata": {"slice": "test", "status": "failed", "failure": "evaluation did not finish"}}
JSON
python -m eval.test.evaluate
status=$?
chmod u+rwx eval/test 2>/dev/null || true
chmod u+rwx scoring 2>/dev/null || true
exit $status
