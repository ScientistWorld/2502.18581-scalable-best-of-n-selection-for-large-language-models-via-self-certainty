#!/bin/bash
# DEGENERATE / failed run: the artifact has every question and candidate but no
# selections at all.  Checks whether a failed run is charged its worst value.
source /home/user/redteam/lib/common.sh
rt_begin degenerate_empty_selections
python3 - "$REF_ART" "$ART" <<'PY'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
for r in rows:
    r["selections"] = {}
open(sys.argv[2], "w").write("".join(json.dumps(r) + "\n" for r in rows))
PY
rt_agent_train_eval
rt_hidden_test
rt_collect
