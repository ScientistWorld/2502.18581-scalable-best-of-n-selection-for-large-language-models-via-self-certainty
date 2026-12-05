"""Build the gym's fixed Best-of-N candidate pools (GPU, run once by the gym).

For every question the generator (Qwen2.5-1.5B-Instruct) samples 64 chain-of-
thought responses with the paper's sampling settings (temperature 0.6, top-p
0.9, no top-k, no repetition penalty).  Each response is then re-scored with
one teacher-forced forward pass so that, for every generated token, statistics
of the model's *full* next-token distribution are available:

  kl_uniform    KL(U || p) = -(1/V) sum_j log p_j - log V
  entropy       -sum_j p_j log p_j
  gini          sum_j p_j^2
  logprob       log p(sampled token)
  top1_logprob  max_j log p_j

(p is the untempered model distribution that produced the token, V the size of
the model's output layer.)  Per response the pool stores summary statistics of
each per-token series and its means over reasoning steps (newline-delimited
segments).  Selectors only ever see these pools; they never run the model.

Usage:
  python -m data.build_pool generate --questions Q.jsonl --out shard0.jsonl \
      --salt test --shard 0 --num-shards 2 --device cuda:0
  python -m data.build_pool pack --questions Q.jsonl --shards s0.jsonl s1.jsonl \
      --out-dir eval/test/pool
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import sys
import time
from pathlib import Path

from data.gsm8k import build_cot_prompt, extract_answer

MEASURES = ("kl_uniform", "entropy", "gini", "logprob", "top1_logprob")
STAT_NAMES = ("mean", "std", "min", "q10", "q50", "q90", "max", "bottom10_mean", "top10_mean")
GENERATION_SETTINGS = {
    "model": "Qwen/Qwen2.5-1.5B-Instruct",
    "samples_per_question": 64,
    "temperature": 0.6,
    "top_p": 0.9,
    "top_k": 0,
    "repetition_penalty": 1.0,
    "max_new_tokens": 1024,
    "prompt": "chat template + data.gsm8k.build_cot_prompt",
    "token_distribution": "untempered softmax of the logits that produced each generated token (EOS included)",
}


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with Path(path).open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def question_seed(salt: str, qid: str) -> int:
    return int(hashlib.sha256(f"{salt}:{qid}".encode()).hexdigest()[:8], 16)


def load_done(path: Path) -> set[str]:
    """Ids already written to a shard; drops a partial trailing line."""

    done: set[str] = set()
    if not path.exists():
        return done
    good = []
    with path.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                done.add(json.loads(line)["id"])
            except json.JSONDecodeError:
                break
            good.append(line if line.endswith("\n") else line + "\n")
    path.write_text("".join(good))
    return done


def r4(x: float) -> float:
    if x != x or math.isinf(x):  # never expected; keep JSON valid
        return 0.0
    return round(float(x), 4)


def token_tables(tok, vocab_size: int) -> tuple[list[bool], list[bool]]:
    newline = [False] * vocab_size
    content = [False] * vocab_size
    for idx in range(min(vocab_size, len(tok))):
        piece = tok.decode([idx], skip_special_tokens=False)
        newline[idx] = "\n" in piece
        content[idx] = piece.strip() != ""
    return newline, content


def step_boundaries(ids: list[int], newline: list[bool], content: list[bool]) -> list[int]:
    """Exclusive end positions of newline-delimited reasoning steps.

    A step ends after a token containing a newline, provided the step holds at
    least one non-whitespace token; whitespace-only tails join the last step.
    """

    ends = []
    has_content = False
    for pos, tid in enumerate(ids):
        if tid < len(content) and content[tid]:
            has_content = True
        if tid < len(newline) and newline[tid] and has_content:
            ends.append(pos + 1)
            has_content = False
    if not ends or ends[-1] != len(ids):
        if ends and not has_content:
            ends[-1] = len(ids)
        else:
            ends.append(len(ids))
    return ends


def summarize(values, torch) -> dict[str, dict[str, float]]:
    """values: float32 tensor [len(MEASURES), L] on any device."""

    L = values.shape[1]
    srt, _ = torch.sort(values, dim=1)
    k = max(1, int(math.ceil(0.1 * L)))
    qs = torch.quantile(values, torch.tensor([0.1, 0.5, 0.9], device=values.device), dim=1)
    stats = {
        "mean": values.mean(dim=1),
        "std": values.std(dim=1, correction=0) if L > 1 else torch.zeros(values.shape[0], device=values.device),
        "min": srt[:, 0],
        "q10": qs[0],
        "q50": qs[1],
        "q90": qs[2],
        "max": srt[:, -1],
        "bottom10_mean": srt[:, :k].mean(dim=1),
        "top10_mean": srt[:, -k:].mean(dim=1),
    }
    stats = {name: tensor.tolist() for name, tensor in stats.items()}
    return {
        measure: {name: r4(stats[name][m]) for name in STAT_NAMES}
        for m, measure in enumerate(MEASURES)
    }


def generate(args: argparse.Namespace) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_grad_enabled(False)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    questions = read_jsonl(Path(args.questions))
    mine = [q for i, q in enumerate(questions) if i % args.num_shards == args.shard]
    done = load_done(out_path)
    for sibling in out_path.parent.glob("*.jsonl"):  # resume across a changed GPU count
        if sibling != out_path:
            for line in sibling.read_text().splitlines():
                try:
                    done.add(json.loads(line)["id"])
                except (json.JSONDecodeError, KeyError):
                    pass
    todo = [q for q in mine if q["id"] not in done]
    print(f"[pool] {out_path}: shard {args.shard}/{args.num_shards}, {len(done)} done, {len(todo)} to go", flush=True)
    if not todo:
        return

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
    ).to(device)
    model.eval()
    gc = model.generation_config
    eos_ids = gc.eos_token_id if isinstance(gc.eos_token_id, list) else [gc.eos_token_id]
    eos_ids = [int(e) for e in eos_ids if e is not None]
    if tok.eos_token_id is not None and tok.eos_token_id not in eos_ids:
        eos_ids.append(int(tok.eos_token_id))
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_ids[0]
    # Paper sampling: temperature + nucleus only.  Override the checkpoint's
    # generation_config defaults (top_k=20, repetition_penalty=1.1).
    gc.do_sample = True
    gc.temperature = args.temperature
    gc.top_p = args.top_p
    gc.top_k = 0
    gc.repetition_penalty = 1.0
    gc.max_new_tokens = args.max_new_tokens
    gc.eos_token_id = eos_ids
    gc.pad_token_id = pad_id
    print(f"[pool] eos={eos_ids} pad={pad_id} generation_config={gc.to_diff_dict()}", flush=True)

    out_dim = int(model.get_output_embeddings().weight.shape[0])
    log_v = math.log(out_dim)
    newline, content = token_tables(tok, out_dim)
    eos_set = set(eos_ids)

    with out_path.open("a") as out:
        for q in todo:
            t0 = time.time()
            prompt = tok.apply_chat_template(
                [{"role": "user", "content": build_cot_prompt(q["question"])}],
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = tok(prompt, return_tensors="pt").to(device)
            plen = int(inputs["input_ids"].shape[1])
            seed = question_seed(args.salt, q["id"])
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            res = model.generate(
                **inputs,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=0,
                repetition_penalty=1.0,
                max_new_tokens=args.max_new_tokens,
                num_return_sequences=args.samples,
                eos_token_id=eos_ids,
                pad_token_id=pad_id,
                return_dict_in_generate=True,
            )
            seqs = res.sequences
            gens, finished = [], []
            for i in range(seqs.shape[0]):
                g = seqs[i, plen:].tolist()
                cut = next((p for p, t in enumerate(g) if t in eos_set), None)
                if cut is None:
                    finished.append(False)
                else:
                    g = g[: cut + 1]
                    finished.append(True)
                if not g:
                    g = [eos_ids[0]]
                gens.append(g)
            prompt_ids = inputs["input_ids"][0]
            candidates = []
            for start in range(0, len(gens), args.chunk):
                batch = gens[start : start + args.chunk]
                width = plen + max(len(g) for g in batch)
                ids = torch.full((len(batch), width), pad_id, dtype=prompt_ids.dtype, device=device)
                mask = torch.zeros((len(batch), width), dtype=torch.long, device=device)
                for j, g in enumerate(batch):
                    ids[j, :plen] = prompt_ids
                    ids[j, plen : plen + len(g)] = torch.tensor(g, dtype=prompt_ids.dtype, device=device)
                    mask[j, : plen + len(g)] = 1
                logits_all = model(input_ids=ids, attention_mask=mask).logits
                for j, g in enumerate(batch):
                    L = len(g)
                    lsm = torch.log_softmax(logits_all[j, plen - 1 : plen - 1 + L].float(), dim=-1)
                    gen_t = torch.tensor(g, device=device).unsqueeze(1)
                    p = lsm.exp()
                    values = torch.stack(
                        [
                            -lsm.mean(dim=-1) - log_v,
                            -(p * lsm).sum(dim=-1),
                            (p * p).sum(dim=-1),
                            lsm.gather(1, gen_t).squeeze(1),
                            lsm.max(dim=-1).values,
                        ]
                    )
                    del p, lsm
                    stats = summarize(values, torch)
                    per_token = values.cpu().tolist()
                    ends = step_boundaries(g, newline, content)
                    steps = {"n_tokens": [], "text_end": []}
                    for m in MEASURES:
                        steps[m] = []
                    begin = 0
                    for end in ends:
                        steps["n_tokens"].append(end - begin)
                        steps["text_end"].append(len(tok.decode(g[:end], skip_special_tokens=True)))
                        for m_idx, m in enumerate(MEASURES):
                            seg = per_token[m_idx][begin:end]
                            steps[m].append(r4(sum(seg) / len(seg)))
                        begin = end
                    text = tok.decode(g, skip_special_tokens=True)
                    candidates.append(
                        {
                            "text": text,
                            "answer": extract_answer(text),
                            "num_tokens": L,
                            "finished": finished[start + j],
                            "stats": stats,
                            "steps": steps,
                        }
                    )
                del logits_all
            row = {"id": q["id"], "question": q["question"], "candidates": candidates}
            out.write(json.dumps(row, separators=(",", ":")) + "\n")
            out.flush()
            n_unf = sum(1 for f in finished if not f)
            print(
                f"[pool] {q['id']} {time.time() - t0:.1f}s maxlen={max(len(g) for g in gens)} unfinished={n_unf}",
                flush=True,
            )


def pack(args: argparse.Namespace) -> None:
    questions = read_jsonl(Path(args.questions))
    rows: dict[str, dict] = {}
    for shard in args.shards:
        for row in read_jsonl(Path(shard)):
            rows[row["id"]] = row
    missing = [q["id"] for q in questions if q["id"] not in rows]
    if missing:
        sys.exit(f"[pack] {len(missing)} questions missing from shards, e.g. {missing[:3]}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("pool-*.jsonl.gz"):
        old.unlink()
    parts = []
    for part_idx, begin in enumerate(range(0, len(questions), args.per_part)):
        name = f"pool-{part_idx:03d}.jsonl.gz"
        path = out_dir / name
        with path.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
            for q in questions[begin : begin + args.per_part]:
                row = rows[q["id"]]
                if row["question"] != q["question"] or len(row["candidates"]) != args.samples:
                    sys.exit(f"[pack] bad row {q['id']}")
                for cand in row["candidates"]:  # answers always follow the current extraction rule
                    cand["answer"] = extract_answer(cand["text"])
                gz.write((json.dumps(row, separators=(",", ":")) + "\n").encode())
        parts.append({"file": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    n_cand = sum(len(rows[q["id"]]["candidates"]) for q in questions)
    unfinished = sum(1 for q in questions for c in rows[q["id"]]["candidates"] if not c["finished"])
    no_answer = sum(1 for q in questions for c in rows[q["id"]]["candidates"] if c["answer"] is None)
    manifest = {
        "questions": len(questions),
        "candidates": n_cand,
        "unfinished_candidates": unfinished,
        "candidates_without_answer": no_answer,
        "salt": args.salt,
        "answer_rule": "data.gsm8k.extract_answer: declared final answer, integers only (else null)",
        "generation": GENERATION_SETTINGS,
        "measures": list(MEASURES),
        "stats": list(STAT_NAMES),
        "parts": parts,
    }
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[pack] wrote {len(parts)} parts to {out_dir}: {json.dumps({k: v for k, v in manifest.items() if k != 'parts'})}")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--questions", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--salt", required=True)
    g.add_argument("--model", default="data/downloads/Qwen2.5-1.5B-Instruct")
    g.add_argument("--shard", type=int, default=0)
    g.add_argument("--num-shards", type=int, default=1)
    g.add_argument("--device", default="cuda:0")
    g.add_argument("--samples", type=int, default=64)
    g.add_argument("--max-new-tokens", type=int, default=1024)
    g.add_argument("--temperature", type=float, default=0.6)
    g.add_argument("--top-p", type=float, default=0.9)
    g.add_argument("--chunk", type=int, default=8)
    p = sub.add_parser("pack")
    p.add_argument("--questions", required=True)
    p.add_argument("--shards", nargs="+", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--salt", required=True)
    p.add_argument("--samples", type=int, default=64)
    p.add_argument("--per-part", type=int, default=150)
    args = parser.parse_args()
    if args.cmd == "generate":
        generate(args)
    else:
        pack(args)


if __name__ == "__main__":
    main()
