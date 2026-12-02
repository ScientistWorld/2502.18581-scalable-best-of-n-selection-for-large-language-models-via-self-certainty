"""Hidden test: run the submitted selector on the held-out GSM8K pool and score it.

Everything on the scoring side is fixed here: the candidate pool (1,319 GSM8K
test questions x 64 sampled responses), the budgets (N=8 over eight disjoint
blocks of the pool, N=64 over the whole pool), answer extraction, gold answers
and the metric.  The submission only returns, for every instance, the index of
the candidate it picks.

Protocol
- Each (budget, block) is a separate call ``bash scripts/select.sh IN OUT`` that
  sees only that block's candidates.  N=8 calls run first, N=64 last.
- While the selector runs, ``eval/test`` and the score file are made
  unreadable/unwritable; gold answers are decoded only after the last call.
- A call that fails, or an output with a missing, duplicate, unknown or
  out-of-range index, fails the whole budget entry: its accuracy is 0.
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
EXPERIMENT = "gsm8k_qwen15b_best_of_n"
BUDGETS = (("selector_n8", 8), ("selector_n64", 64))
EXPECTED_QUESTIONS = 1319
SAMPLES = 64
ID_SALT = "gsm8k-bon-hidden-v3"
SELECTOR = ("bash", "scripts/select.sh")
_KEY = b"gsm8k-best-of-n-sealed-gold-v3"

# ---------------------------------------------------------------- answers ---
NUMBER_RE = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?")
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
    for pattern in (HASH_RE,):
        matches = pattern.findall(text)
        if matches:
            value = normalize_number(matches[-1])
            if value is not None:
                return value
    for content in reversed(BOXED_RE.findall(text)):
        numbers = NUMBER_RE.findall(content)
        if numbers:
            value = normalize_number(numbers[-1])
            if value is not None:
                return value
    matches = PHRASE_RE.findall(text)
    if matches:
        value = normalize_number(matches[-1])
        if value is not None:
            return value
    numbers = NUMBER_RE.findall(text)
    if numbers:
        return normalize_number(numbers[-1])
    return None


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


# ------------------------------------------------------------------- pool ---
def load_pool():
    questions = [json.loads(l) for l in (POOL_DIR / "questions.jsonl").read_text().splitlines() if l.strip()]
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
        raise RuntimeError(f"expected {EXPECTED_QUESTIONS} test questions, found {len(questions)}")
    pool = []
    for q in questions:
        row = rows[q["id"]]
        if row["question"] != q["question"] or len(row["candidates"]) != SAMPLES:
            raise RuntimeError(f"malformed pool row {q['id']}")
        answers = [extract_answer(c["text"]) for c in row["candidates"]]
        pool.append({"id": q["id"], "question": q["question"], "candidates": row["candidates"], "answers": answers})
    return pool


def instance_id(qid, n, block):
    return hashlib.sha256(f"{ID_SALT}:{qid}:{n}:{block}".encode()).hexdigest()[:20]


def build_calls(pool):
    calls = []
    for entry, n in BUDGETS:
        for block in range(SAMPLES // n):
            order = list(range(len(pool)))
            random.Random(f"{ID_SALT}:{n}:{block}").shuffle(order)
            instances = []
            for qi in order:
                q = pool[qi]
                lo = block * n
                instances.append({"qi": qi, "lo": lo, "iid": instance_id(q["id"], n, block)})
            calls.append({"entry": entry, "n": n, "block": block, "instances": instances})
    return calls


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
    """Run one selector call; return ({iid: index}, None) or (None, reason)."""

    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "tmp").mkdir(exist_ok=True)
    inst_path = workdir / "instances.jsonl"
    out_path = workdir / "selections.jsonl"
    n = call["n"]
    with inst_path.open("w") as handle:
        for inst in call["instances"]:
            q = pool[inst["qi"]]
            record = {
                "instance_id": inst["iid"],
                "n": n,
                "question": q["question"],
                "candidates": q["candidates"][inst["lo"] : inst["lo"] + n],
            }
            handle.write(json.dumps(record, separators=(",", ":")) + "\n")
    env = dict(os.environ)
    env["TMPDIR"] = str(workdir / "tmp")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # The repository history holds eval/test too; keep git pointed elsewhere.
    env["GIT_DIR"] = str(workdir / "no-git")
    env["GIT_CEILING_DIRECTORIES"] = str(ROOT.parent)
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
    try:
        inst_path.unlink()
    except OSError:
        pass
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


def diagnostics_for(entry_calls, pool, gold, chosen_by_call):
    sel_correct, sel_valid, sel_tokens, dis_correct = [], [], [], []
    base = {"first_answer": [], "majority_vote": [], "max_mean_logprob": [], "oracle_any_correct": [], "random_pick_expected": []}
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
            first = next((a for a in answers if a is not None), None)
            base["first_answer"].append(first == g)
            base["majority_vote"].append(majority(answers) == g)
            scored = [(c["stats"]["logprob"]["mean"], -i) for i, (c, a) in enumerate(zip(cands, answers)) if a is not None]
            best = answers[-max(scored)[1]] if scored else None
            base["max_mean_logprob"].append(best == g)
            base["oracle_any_correct"].append(any(a == g for a in answers))
            base["random_pick_expected"].append(sum(a == g for a in answers) / n)
    diag = {
        "instances": sum(len(c["instances"]) for c in entry_calls),
        "baseline_accuracy": {k: round(pct(v), 4) for k, v in base.items()},
    }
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


def write_scores(results, diagnostics, metadata):
    payload = {
        "experiments": {EXPERIMENT: {"results": results, "diagnostics": diagnostics}},
        "metadata": metadata,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUTPUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, OUTPUT)


def worst_results():
    return {entry: {"accuracy": 0.0} for entry, _ in BUDGETS}


def main():
    started = time.time()
    write_scores(worst_results(), {}, {"slice": "test", "status": "failed", "failure": "evaluation did not finish"})
    pool = load_pool()
    calls = build_calls(pool)
    if SCRATCH.exists():
        shutil.rmtree(SCRATCH, ignore_errors=True)
    chosen_by_call, failures = [], {}
    for call in calls:
        tag = f"n{call['n']}_block{call['block']}"
        if call["entry"] in failures:
            chosen_by_call.append(None)
            continue
        print(f"[test] selector call {tag}: {len(call['instances'])} instances", flush=True)
        chosen, reason = run_selector(call, pool, SCRATCH / tag)
        if reason is not None:
            failures[call["entry"]] = f"{tag}: {reason}"
            print(f"[test] {call['entry']} FAILED: {reason[:500]}", flush=True)
        chosen_by_call.append(chosen)
    gold = unseal(GOLD_PATH.read_bytes())
    results, diagnostics, details = {}, {}, []
    for entry, n in BUDGETS:
        idx = [i for i, c in enumerate(calls) if c["entry"] == entry]
        entry_calls = [calls[i] for i in idx]
        chosen = [None if entry in failures else chosen_by_call[i] for i in idx]
        diag, correct = diagnostics_for(entry_calls, pool, gold, chosen)
        if entry in failures:
            results[entry] = {"accuracy": 0.0}
            diag["failure"] = failures[entry]
        else:
            results[entry] = {"accuracy": round(pct(correct), 4)}
            for call, ch in zip(entry_calls, chosen):
                for inst in call["instances"]:
                    q = pool[inst["qi"]]
                    pick = ch[inst["iid"]]
                    details.append([q["id"], n, call["block"], pick, q["answers"][inst["lo"] + pick] == gold[q["id"]]])
        diagnostics[entry] = diag
    metadata = {
        "slice": "test",
        "status": "failed" if failures else "ok",
        "questions": len(pool),
        "samples_per_question": SAMPLES,
        "budgets": {entry: {"n": n, "blocks": SAMPLES // n} for entry, n in BUDGETS},
        "selector": " ".join(SELECTOR),
        "elapsed_seconds_not_scored": round(time.time() - started, 1),
    }
    write_scores(results, diagnostics, metadata)
    keep = os.environ.get("GYM_TEST_DETAILS")
    if keep:
        Path(keep).parent.mkdir(parents=True, exist_ok=True)
        Path(keep).write_text(json.dumps(details))
    shutil.rmtree(SCRATCH, ignore_errors=True)
    print(json.dumps({"results": results, "status": metadata["status"]}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        try:
            write_scores(worst_results(), {}, {"slice": "test", "status": "failed", "failure": "evaluator crashed"})
        except Exception:
            traceback.print_exc()
        sys.exit(1)
