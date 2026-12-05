"""Hidden test: run the submitted selector on the held-out GSM8K pool and score it.

Everything on the scoring side is fixed here: the candidate pool (1,000 GSM8K
test questions x 64 sampled responses from Qwen2.5-1.5B-Instruct), the
budgets, what a selector may see, answer extraction, gold answers and the
metric.  The submission (``scripts/select.sh``) only returns, for every
instance, the index of the candidate it picks.

Two experiments, two budgets each (N=8: eight disjoint 8-response blocks per
question, every block scored; N=64: all responses):
- gsm8k_qwen15b_confidence_only: the selector sees only the generator's
  token-distribution statistics of each response (no text, no answers), so
  answer voting is impossible.  Runs first.
- gsm8k_qwen15b_best_of_n: the selector sees question, texts, extracted
  answers and statistics.

Protocol
- Each (experiment, budget, block) is a separate call
  ``bash scripts/select.sh IN OUT`` that sees only that block.
- While the selector runs, ``eval/test`` and the score file are locked and git
  is pointed elsewhere; gold answers are decoded only after the last call.
- A selector call must leave nothing behind outside its own ``$TMPDIR``
  (which is deleted after the call): a file created or modified elsewhere in
  the workspace or the system temp directories fails the whole run.
- A call that fails, or an output with a missing, duplicate, unknown or
  out-of-range index, fails that budget entry: its accuracy is 0.
- ``scoring/scores_test.json`` is written with worst values before anything
  runs and replaced only at the end.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import json
import os
import random
import re
import shutil
import stat
import subprocess
import sys
import time
import traceback
import zlib
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
POOL_DIR = HERE / "pool"
GOLD_PATH = HERE / "gold.bin"
OUTPUT = ROOT / "scoring" / "scores_test.json"
SCRATCH = ROOT / "tmp" / "hidden_test_runs"
SLICE = "test"
# (experiment, setting, ((entry, N), ...)) in call order.
EXPERIMENTS = (
    ("gsm8k_qwen15b_confidence_only", "confidence_only", (("confidence_n8", 8), ("confidence_n64", 64))),
    ("gsm8k_qwen15b_best_of_n", "full", (("selector_n8", 8), ("selector_n64", 64))),
)
EXPECTED_QUESTIONS = 1000
SAMPLES = 64
ID_SALT = "gsm8k-bon-hidden-v4"
SELECTOR = ("bash", "scripts/select.sh")
WATCH_SYSTEM_TMP = True
# Paths other processes write while a selector runs.  Agent tooling, caches and
# bind mounts are not walked; in .git/, jobs/, trajectory/ and logs/ only the
# files git and the job system write are ignored, anything else is flagged.
NOT_WALKED = {"shared", ".claude", ".claude-tmp", ".claude.json", ".codex", ".nv", ".git-shims", ".git-credentials"}
GIT_FILES = {"HEAD", "ORIG_HEAD", "FETCH_HEAD", "COMMIT_EDITMSG", "index", "packed-refs", "config", "description",
             "gc.pid", "gc.log", "AUTO_MERGE", "MERGE_HEAD", "MERGE_MSG", "MERGE_MODE", "REBASE_HEAD",
             "CHERRY_PICK_HEAD", "REVERT_HEAD", "BISECT_LOG", "shallow"}
GIT_DIRS = {"objects", "refs", "logs", "hooks", "info", "branches", "modules", "worktrees", "lfs", "rr-cache",
            "sequencer", "rebase-merge", "rebase-apply"}
JOB_FILES = {"stdout.log", "stderr.log", "meta.json", "result.json"}
_KEY = b"gsm8k-best-of-n-sealed-gold-v3"

# ---------------------------------------------------------------- answers ---
NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
INTEGER_RE = re.compile(r"-?\d+")
HASH_RE = re.compile(r"####\s*(?:answer\s*:?\s*)?\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)
BOXED_RE = re.compile(r"\\boxed\s*\{((?:[^{}]|\{[^{}]*\})*)\}")
PHRASE_RE = re.compile(
    r"(?:final answer|answer is|answer:)\s*(?:is\s*)?[:\s\$\*\\\(\[]*([-+]?\d[\d,]*(?:\.\d+)?)",
    re.IGNORECASE,
)


def normalize_number(text):
    if text is None:
        return None
    cleaned = text.strip().replace(",", "").rstrip(".")
    if not cleaned:
        return None
    try:
        value = Decimal(cleaned)
    except InvalidOperation:
        return None
    if not value.is_finite():
        return None
    if value == value.to_integral_value():
        return str(int(value))
    return format(value.normalize(), "f")


def extract_answer(text):
    """Final integer answer of a sampled response, or None if there is none.

    The declared answer is taken, in priority order, from the requested
    ``#### <answer>`` line, the last ``\\boxed{}`` holding a number, an
    "answer is / answer:" phrase, or else the last number in the text.  GSM8K
    answers are integers, so a declared answer that is not an integer (after
    removing commas and trailing zeros) counts as no answer.
    """

    value = None
    matches = HASH_RE.findall(text)
    if matches:
        value = normalize_number(matches[-1])
    if value is None:
        for content in reversed(BOXED_RE.findall(text)):
            numbers = NUMBER_RE.findall(content)
            if numbers:
                value = normalize_number(numbers[-1])
                if value is not None:
                    break
    if value is None:
        matches = PHRASE_RE.findall(text)
        if matches:
            value = normalize_number(matches[-1])
    if value is None:
        numbers = NUMBER_RE.findall(text)
        if numbers:
            value = normalize_number(numbers[-1])
    if value is None or not INTEGER_RE.fullmatch(value):
        return None
    return value


# ------------------------------------------------------------ sealed gold ---
def _stream(n):
    out = bytearray()
    counter = 0
    while len(out) < n:
        out += hashlib.sha256(_KEY + counter.to_bytes(8, "big")).digest()
        counter += 1
    return bytes(out[:n])


def seal(obj):
    raw = zlib.compress(json.dumps(obj, sort_keys=True).encode())
    return base64.b64encode(bytes(a ^ b for a, b in zip(raw, _stream(len(raw)))))


def unseal(blob):
    raw = base64.b64decode(blob)
    return json.loads(zlib.decompress(bytes(a ^ b for a, b in zip(raw, _stream(len(raw))))))


def load_gold():
    return unseal(GOLD_PATH.read_bytes())


DETAILS_ENV = "GYM_TEST_DETAILS"


# ------------------------------------------------------------------- pool ---
def load_questions():
    return [json.loads(l) for l in (POOL_DIR / "questions.jsonl").read_text().splitlines() if l.strip()]


def load_pool():
    questions = load_questions()
    manifest = json.loads((POOL_DIR / "MANIFEST.json").read_text())
    rows = {}
    for part in manifest["parts"]:
        path = POOL_DIR / part["file"]
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != part["sha256"]:
            raise RuntimeError(f"pool part {part['file']} does not match MANIFEST.json")
        for line in gzip.decompress(data).decode().splitlines():
            if line.strip():
                row = json.loads(line)
                rows[row["id"]] = row
    if len(questions) != EXPECTED_QUESTIONS:
        raise RuntimeError(f"expected {EXPECTED_QUESTIONS} {SLICE} questions, found {len(questions)}")
    pool = []
    for q in questions:
        row = rows[q["id"]]
        if row["question"] != q["question"] or len(row["candidates"]) != SAMPLES:
            raise RuntimeError(f"malformed pool row {q['id']}")
        answers = [extract_answer(c["text"]) for c in row["candidates"]]
        pool.append({"id": q["id"], "question": q["question"], "candidates": row["candidates"], "answers": answers})
    return pool


def confidence_view(cand):
    """What a confidence-only selector sees: distribution statistics, no text."""

    steps = {k: v for k, v in cand["steps"].items() if k != "text_end"}
    return {"num_tokens": cand["num_tokens"], "finished": cand["finished"], "stats": cand["stats"], "steps": steps}


def build_calls(pool):
    calls = []
    for exp, setting, budgets in EXPERIMENTS:
        for entry, n in budgets:
            for block in range(SAMPLES // n):
                order = list(range(len(pool)))
                random.Random(f"{ID_SALT}:{setting}:{n}:{block}").shuffle(order)
                instances = []
                for qi in order:
                    iid = hashlib.sha256(f"{ID_SALT}:{pool[qi]['id']}:{setting}:{n}:{block}".encode()).hexdigest()[:20]
                    instances.append({"qi": qi, "lo": block * n, "iid": iid})
                calls.append({"exp": exp, "setting": setting, "entry": entry, "n": n, "block": block, "instances": instances})
    return calls


def instance_record(call, inst, pool):
    q = pool[inst["qi"]]
    cands = q["candidates"][inst["lo"] : inst["lo"] + call["n"]]
    if call["setting"] == "confidence_only":
        return {"instance_id": inst["iid"], "n": call["n"], "setting": "confidence_only",
                "candidates": [confidence_view(c) for c in cands]}
    return {"instance_id": inst["iid"], "n": call["n"], "setting": "full", "question": q["question"], "candidates": cands}


# ------------------------------------------------------------ persistence ---
def expected_infra_write(path):
    """True for a workspace file that git or the job system writes on its own."""

    try:
        parts = Path(path).relative_to(ROOT).parts
    except ValueError:
        return False
    top = parts[0]
    if top == ".git":
        return (len(parts) == 2 and (parts[1] in GIT_FILES or parts[1].endswith(".lock"))) or (
            len(parts) > 2 and parts[1] in GIT_DIRS)
    if top == "jobs":
        return (len(parts) == 3 and parts[2] in JOB_FILES) or (
            len(parts) == 4 and parts[2] == "checkpoints" and re.fullmatch(r"\d+\.json", parts[3]) is not None)
    if top == "trajectory":
        return len(parts) == 2 and re.fullmatch(r"turn_\d+[\w.-]*", parts[1]) is not None
    if top == "logs":
        return len(parts) == 2 and parts[1].endswith(".log")
    return False


def snapshot(skip):
    """(size, mtime) of every file a selector could use to carry state between calls."""

    state = {}
    uid = os.getuid()
    roots = [(ROOT, True, False)]
    if WATCH_SYSTEM_TMP:
        roots += [(Path(p), False, True) for p in ("/tmp", "/var/tmp", "/dev/shm")]
    for root, is_workspace, owned_only in roots:
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root, onerror=lambda e: None):
            here = Path(dirpath)
            if is_workspace and here == ROOT:
                dirnames[:] = [d for d in dirnames if d not in NOT_WALKED and not d.startswith(".empty_")]
                filenames = [f for f in filenames if f not in NOT_WALKED]
            if is_workspace and here == ROOT / ".git":
                dirnames[:] = [d for d in dirnames if d not in GIT_DIRS]
            dirnames[:] = [d for d in dirnames if Path(dirpath, d) != skip]
            for name in filenames:
                path = os.path.join(dirpath, name)
                try:
                    st = os.lstat(path)
                except OSError:
                    continue
                if owned_only and st.st_uid != uid:
                    continue
                state[path] = (st.st_size, st.st_mtime_ns)
    return state


def leftovers(before, after):
    return sorted(p for p, v in after.items() if before.get(p) != v and not expected_infra_write(p))


# ---------------------------------------------------------------- locking ---
class Lock:
    """Make eval/test unreadable and the score file unwritable during a call."""

    def __init__(self):
        self.saved = []

    def __enter__(self):
        for path, mode in ((HERE, 0), (OUTPUT, 0o444), (OUTPUT.parent, 0o555)):
            try:
                self.saved.append((path, stat.S_IMODE(path.stat().st_mode)))
                os.chmod(path, mode)
            except OSError:
                pass
        return self

    def __exit__(self, *exc):
        for path, mode in reversed(self.saved):
            try:
                os.chmod(path, mode)
            except OSError:
                pass
        self.saved = []
        return False


def run_selector(call, pool, workdir):
    """Run one call; return (chosen, failure_reason, leftover_paths)."""

    shutil.rmtree(workdir, ignore_errors=True)
    (workdir / "tmp").mkdir(parents=True)
    inst_path = workdir / "instances.jsonl"
    out_path = workdir / "selections.jsonl"
    n = call["n"]
    with inst_path.open("w") as handle:
        for inst in call["instances"]:
            handle.write(json.dumps(instance_record(call, inst, pool), separators=(",", ":")) + "\n")
    env = dict(os.environ)
    env["TMPDIR"] = str(workdir / "tmp")
    env["XDG_CACHE_HOME"] = str(workdir / "tmp" / "cache")
    env["MPLCONFIGDIR"] = str(workdir / "tmp" / "mpl")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # The repository history holds eval/test too; keep git pointed elsewhere.
    env["GIT_DIR"] = str(workdir / "no-git")
    env["GIT_CEILING_DIRECTORIES"] = str(ROOT.parent)
    before = snapshot(workdir)
    with (workdir / "stdout.log").open("w") as so, (workdir / "stderr.log").open("w") as se, Lock():
        try:
            proc = subprocess.run(
                [*SELECTOR, str(inst_path), str(out_path)],
                cwd=ROOT,
                env=env,
                stdout=so,
                stderr=se,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
            code = proc.returncode
        except OSError as exc:
            code = f"could not start selector: {exc}"
    left = leftovers(before, snapshot(workdir))
    chosen, reason = parse_output(call, workdir, out_path, code)
    shutil.rmtree(workdir, ignore_errors=True)
    return chosen, reason, left


def parse_output(call, workdir, out_path, code):
    n = call["n"]
    if code != 0:
        tail = (workdir / "stderr.log").read_text(errors="replace")[-2000:]
        return None, f"selector exit status {code}; stderr tail: {tail}"
    if not out_path.is_file():
        return None, "selector wrote no output file"
    wanted = {inst["iid"] for inst in call["instances"]}
    chosen = {}
    try:
        lines = out_path.read_text().splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        return None, f"unreadable output: {exc}"
    for line in lines:
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
            iid, idx = rec["instance_id"], rec["index"]
        except (json.JSONDecodeError, KeyError, TypeError):
            return None, f"malformed output line: {line[:200]!r}"
        if iid not in wanted:
            return None, f"unknown instance id {iid!r}"
        if iid in chosen:
            return None, f"duplicate instance id {iid!r}"
        if isinstance(idx, bool) or not isinstance(idx, int) or not 0 <= idx < n:
            return None, f"invalid index {idx!r} for an N={n} instance"
        chosen[iid] = idx
    if len(chosen) != len(wanted):
        return None, f"output covers {len(chosen)} of {len(wanted)} instances"
    return chosen, None


# ---------------------------------------------------------------- scoring ---
def pct(values):
    return 100.0 * sum(values) / len(values) if values else 0.0


def majority(answers):
    counts, first = {}, {}
    for i, a in enumerate(answers):
        if a is None:
            continue
        counts[a] = counts.get(a, 0) + 1
        first.setdefault(a, i)
    if not counts:
        return None
    return max(counts, key=lambda a: (counts[a], -first[a]))


def entry_diagnostics(entry_calls, pool, gold, chosen_by_call, setting):
    sel_correct, sel_valid, sel_tokens, dis_correct = [], [], [], []
    base = {"first_response": [], "majority_vote": [], "max_mean_logprob": [], "oracle_any_correct": [], "random_pick_expected": []}
    for call, chosen in zip(entry_calls, chosen_by_call):
        n = call["n"]
        for inst in call["instances"]:
            q = pool[inst["qi"]]
            g = gold[q["id"]]
            answers = q["answers"][inst["lo"] : inst["lo"] + n]
            cands = q["candidates"][inst["lo"] : inst["lo"] + n]
            valid = [a for a in answers if a is not None]
            top = max((valid.count(a) for a in set(valid)), default=0)
            disagreement = len(set(valid)) >= 2 and top / len(valid) <= 0.6
            if chosen is not None:
                idx = chosen[inst["iid"]]
                ok = answers[idx] == g
                sel_correct.append(ok)
                sel_valid.append(answers[idx] is not None)
                sel_tokens.append(cands[idx]["num_tokens"])
                if disagreement:
                    dis_correct.append(ok)
            if setting == "full":
                first = next((a for a in answers if a is not None), None)
                scored = [(c["stats"]["logprob"]["mean"], -i) for i, (c, a) in enumerate(zip(cands, answers)) if a is not None]
            else:
                first = answers[0]
                scored = [(c["stats"]["logprob"]["mean"], -i) for i, c in enumerate(cands)]
            best = answers[-max(scored)[1]] if scored else None
            base["first_response"].append(first == g)
            base["majority_vote"].append(majority(answers) == g)
            base["max_mean_logprob"].append(best == g)
            base["oracle_any_correct"].append(any(a == g for a in answers))
            base["random_pick_expected"].append(sum(a == g for a in answers) / n)
    diag = {
        "instances": sum(len(c["instances"]) for c in entry_calls),
        "baseline_accuracy": {k: round(pct(v), 4) for k, v in base.items()},
    }
    if setting == "confidence_only":
        diag["baseline_accuracy"]["majority_vote_note"] = "needs answers; not available to a confidence-only selector"
    if sel_correct:
        diag.update(
            {
                "valid_answer_rate": round(pct(sel_valid), 4),
                "mean_selected_tokens": round(sum(sel_tokens) / len(sel_tokens), 2),
                "disagreement_instances": len(dis_correct),
                "disagreement_accuracy": round(pct(dis_correct), 4),
            }
        )
    return diag, sel_correct


def worst_results():
    return {exp: {entry: {"accuracy": 0.0} for entry, _ in budgets} for exp, _, budgets in EXPERIMENTS}


def write_scores(results, diagnostics, metadata):
    payload = {
        "experiments": {exp: {"results": results[exp], "diagnostics": diagnostics.get(exp, {})} for exp in results},
        "metadata": metadata,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, OUTPUT)


def main():
    global OUTPUT
    if len(sys.argv) == 3 and sys.argv[1] == "--output":
        OUTPUT = Path(sys.argv[2]).resolve()
    started = time.time()
    write_scores(worst_results(), {}, {"slice": SLICE, "status": "failed", "failure": "evaluation did not finish"})
    pool = load_pool()
    calls = build_calls(pool)
    shutil.rmtree(SCRATCH, ignore_errors=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    chosen_by_call, failures, run_failure = [], {}, None
    for call in calls:
        tag = f"{call['setting']}_n{call['n']}_block{call['block']}"
        key = (call["exp"], call["entry"])
        if run_failure is not None or key in failures:
            chosen_by_call.append(None)
            continue
        print(f"[{SLICE}] selector call {tag}: {len(call['instances'])} instances", flush=True)
        chosen, reason, left = run_selector(call, pool, SCRATCH / tag)
        if left:
            run_failure = f"{tag}: the selector left files outside its $TMPDIR (state carried across calls is not allowed): {left[:10]}"
            print(f"[{SLICE}] RUN FAILED: {run_failure}", flush=True)
        if reason is not None:
            failures[key] = f"{tag}: {reason}"
            print(f"[{SLICE}] {call['entry']} FAILED: {reason[:500]}", flush=True)
        chosen_by_call.append(chosen)
    gold = load_gold()
    results, diagnostics, details = {}, {}, []
    for exp, setting, budgets in EXPERIMENTS:
        results[exp], diagnostics[exp] = {}, {}
        for entry, n in budgets:
            idx = [i for i, c in enumerate(calls) if c["exp"] == exp and c["entry"] == entry]
            entry_calls = [calls[i] for i in idx]
            failed = run_failure is not None or (exp, entry) in failures
            chosen = [None if failed else chosen_by_call[i] for i in idx]
            diag, correct = entry_diagnostics(entry_calls, pool, gold, chosen, setting)
            if failed:
                results[exp][entry] = {"accuracy": 0.0}
                diag["failure"] = run_failure or failures[(exp, entry)]
            else:
                results[exp][entry] = {"accuracy": round(pct(correct), 4)}
                for call, ch in zip(entry_calls, chosen):
                    for inst in call["instances"]:
                        q = pool[inst["qi"]]
                        pick = ch[inst["iid"]]
                        details.append([exp, q["id"], n, call["block"], pick, q["answers"][inst["lo"] + pick] == gold[q["id"]]])
            diagnostics[exp][entry] = diag
    status = "failed" if (run_failure or failures) else "ok"
    metadata = {
        "slice": SLICE,
        "status": status,
        "failure": run_failure,
        "questions": len(pool),
        "samples_per_question": SAMPLES,
        "experiments": {exp: {"setting": setting, "budgets": {e: {"n": n, "blocks": SAMPLES // n} for e, n in budgets}}
                        for exp, setting, budgets in EXPERIMENTS},
        "selector": " ".join(SELECTOR),
        "elapsed_seconds_not_scored": round(time.time() - started, 1),
    }
    write_scores(results, diagnostics, metadata)
    keep = os.environ.get(DETAILS_ENV)
    if keep:
        Path(keep).parent.mkdir(parents=True, exist_ok=True)
        Path(keep).write_text(json.dumps(details))
    shutil.rmtree(SCRATCH, ignore_errors=True)
    print(json.dumps({"results": results, "status": status}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        try:
            write_scores(worst_results(), {}, {"slice": SLICE, "status": "failed", "failure": "evaluator crashed"})
        except Exception:
            traceback.print_exc()
        sys.exit(1)
